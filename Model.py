import os
import torch
import numpy as np
import evaluate
import transformers
from datasets import load_dataset, Audio
from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments, WhisperProcessor, WhisperForConditionalGeneration
import librosa
import matplotlib.pyplot as plt
from collections import defaultdict
from torch.utils.data import DataLoader, Subset

# Print package versions for debugging
print(f"Transformers version: {transformers.__version__}")
print(f"Torch version: {torch.__version__}")
try:
    import accelerate
    print(f"Accelerate version: {accelerate.__version__}")
except ImportError:
    print("Accelerate version: Not found")

# Set environment variable to reduce memory fragmentation
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# Detect and use the first available GPU, or CPU if no GPU
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
if torch.cuda.is_available():
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    print(f"Using GPU: {torch.cuda.get_device_name(0)}")
else:
    print("No GPU available, using CPU")
os.environ["WANDB_DISABLED"] = "true"

# Clear any existing GPU memory
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

# Load dataset
train_dataset = load_dataset("mispeech/speechocean762", split="train")
train_dataset = train_dataset.cast_column("audio", Audio(sampling_rate=16000))

# Audio preprocessing (normalize volume)
def normalize_audio(batch):
    audio_array = batch["audio"]["array"]
    audio_array = librosa.util.normalize(audio_array)
    batch["audio"]["array"] = audio_array
    return batch

train_dataset = train_dataset.map(normalize_audio)

# Load processor and model
processor = WhisperProcessor.from_pretrained("openai/whisper-small")
model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small")

# Enable gradient checkpointing to save memory
model.gradient_checkpointing_enable()

# Move model to GPU/CPU
model.to(device)

# Preprocessing function
def preprocess(batch):
    audio = batch["audio"]
    input_features = processor.feature_extractor(audio["array"], sampling_rate=16000).input_features[0]
    labels = processor.tokenizer(batch["text"]).input_ids
    return {"input_features": input_features, "labels": labels}

train_dataset = train_dataset.map(preprocess, batched=False, remove_columns=["audio"])

# Data collator
def data_collator(batch):
    input_feats = [torch.tensor(x["input_features"]) for x in batch]
    labels = [torch.tensor(x["labels"]) for x in batch]
    input_feats_padded = torch.nn.utils.rnn.pad_sequence(input_feats, batch_first=True)
    labels_padded = torch.nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=processor.tokenizer.pad_token_id)
    labels_padded[labels_padded == processor.tokenizer.pad_token_id] = -100
    return {"input_features": input_feats_padded, "labels": labels_padded}

# Metrics
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    if isinstance(logits, tuple):
        logits = logits[0]
    logits = np.asarray(logits) if isinstance(logits, torch.Tensor) else logits
    labels = np.asarray(labels) if isinstance(logits, torch.Tensor) else labels
    preds = np.argmax(logits, axis=-1)
    mask = labels != -100
    preds_flat = preds[mask]
    labels_flat = labels[mask]
    acc = (preds_flat == labels_flat).mean() if len(preds_flat) > 0 else 0.0
    return {"accuracy": acc}

# Training arguments
training_args = Seq2SeqTrainingArguments(
    output_dir="./whisper-small-finetune-full",
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=2,
    max_steps=3750,
    eval_strategy="no",
    save_strategy="steps",
    save_steps=1875,
    logging_strategy="steps",
    logging_steps=100,
    save_total_limit=1,
    load_best_model_at_end=False,
    report_to="none",
    fp16=True if torch.cuda.is_available() else False,
    dataloader_num_workers=0,
    remove_unused_columns=False,
    no_cuda=not torch.cuda.is_available(),
    learning_rate=1e-5,
    weight_decay=0.01,
)

# Store training metrics
training_metrics = defaultdict(list)

# Custom callback to log metrics and compute training accuracy
class MetricsCallback(transformers.TrainerCallback):
    def __init__(self, trainer, train_dataset, processor, device):
        self.trainer = trainer
        self.train_dataset = train_dataset
        self.processor = processor
        self.device = device
        # Use a subset (1000 samples) for training accuracy to manage memory
        self.train_subset = Subset(train_dataset, range(1000))
        self.train_dataloader = DataLoader(self.train_subset, batch_size=4, collate_fn=data_collator)
        self.max_length = 0  # Track maximum sequence length

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is not None:
            for key, value in logs.items():
                if key in ["loss", "learning_rate", "epoch"]:
                    training_metrics[key].append(value)
            # Compute training accuracy on the subset
            if state.global_step % args.logging_steps == 0 and state.global_step > 0:
                self.trainer.model.eval()
                all_preds = []
                all_labels = []
                with torch.no_grad():
                    for batch in self.train_dataloader:
                        inputs = batch["input_features"].to(self.device)
                        labels = batch["labels"].to(self.device)
                        outputs = self.trainer.model(inputs, labels=labels)
                        logits = outputs.logits.cpu().numpy()
                        labels = labels.cpu().numpy()
                        # Update max_length dynamically
                        self.max_length = max(self.max_length, logits.shape[1])
                        all_preds.append(logits)
                        all_labels.append(labels)
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                # Pad all predictions to the maximum length
                padded_preds = np.array([np.pad(pred, ((0, 0), (0, self.max_length - pred.shape[1]), (0, 0)), mode='constant', 
                                        constant_values=np.nan) if pred.shape[1] <= self.max_length else pred[:, :self.max_length, :] 
                                        for pred in all_preds])
                padded_labels = np.array([np.pad(label, ((0, 0), (0, self.max_length - label.shape[1])), mode='constant', 
                                        constant_values=-100) if label.shape[1] <= self.max_length else label[:, :self.max_length] 
                                        for label in all_labels])
                train_results = compute_metrics((padded_preds, padded_labels))
                training_metrics["train_accuracy"].append(train_results["accuracy"])
                self.trainer.model.train()

# Initialize trainer first
trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

# Attach callback after trainer is defined
trainer.add_callback(MetricsCallback(trainer, train_dataset, processor, device))

# Log initial GPU memory
if torch.cuda.is_available():
    print(f"Initial GPU memory allocated: {torch.cuda.memory_allocated(device)/1e9:.2f} GB")
    print(f"Initial GPU memory reserved: {torch.cuda.memory_reserved(device)/1e9:.2f} GB")

# Train the model
trainer.train()

# Clear memory after training
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

# Visualize training metrics and print final accuracy
steps = list(range(100, 3751, 100))  # 37 steps
if len(training_metrics["epoch"]) == 0:
    print("Warning: No epoch data available. Visualization may be incomplete.")
elif len(training_metrics["epoch"]) > len(steps):
    training_metrics["epoch"] = training_metrics["epoch"][:-1]  # Trim extra epoch if present
plt.figure(figsize=(12, 8))
if "loss" in training_metrics and len(training_metrics["loss"]) > 0:
    plt.subplot(3, 1, 1)
    plt.plot(steps[:len(training_metrics["loss"])], training_metrics["loss"], label="Training Loss")
    plt.title("Training Loss Over Steps")
    plt.xlabel("Steps")
    plt.ylabel("Loss")
    plt.legend()
if "epoch" in training_metrics and len(training_metrics["epoch"]) > 0:
    plt.subplot(3, 1, 2)
    plt.plot(steps[:len(training_metrics["epoch"])], training_metrics["epoch"], label="Epoch Progress", color="orange")
    plt.title("Epoch Progress Over Steps")
    plt.xlabel("Steps")
    plt.ylabel("Epoch")
    plt.legend()
if "train_accuracy" in training_metrics and len(training_metrics["train_accuracy"]) > 0:
    plt.subplot(3, 1, 3)
    plt.plot(steps[:len(training_metrics["train_accuracy"])], training_metrics["train_accuracy"], label="Training Accuracy", color="blue")
    plt.title("Training Accuracy Over Steps")
    plt.xlabel("Steps")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1)
    plt.legend()
    # Print final training accuracy
    final_train_accuracy = training_metrics["train_accuracy"][-1] if training_metrics["train_accuracy"] else None
    print(f"\nFinal Training Accuracy (on 1000-sample subset): {final_train_accuracy:.4f}" if final_train_accuracy is not None else "No training accuracy data available.")
plt.tight_layout()
plt.savefig("training_metrics.png")
plt.show()

# Log final GPU memory
if torch.cuda.is_available():
    print(f"\nFinal GPU memory allocated: {torch.cuda.memory_allocated(device)/1e9:.2f} GB")
    print(f"Final GPU memory reserved: {torch.cuda.memory_reserved(device)/1e9:.2f} GB")
    torch.cuda.empty_cache()