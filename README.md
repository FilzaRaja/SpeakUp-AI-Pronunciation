# AI Powered Pronunciation Training Application (SpeakUp!)

An Android app that helps learners of English practise pronunciation. The learner reads a sentence aloud, the recording is sent to a Python server running an OpenAI **Whisper small** model fine tuned on the **SpeechOcean762** corpus and the app shows the transcription, a score and pronunciation feedback.

> **Source note.** This repository contains the model fine tuning script (`Model.py`) and the project documentation. The Android app and the Flask server (`app.py`) were implemented and demonstrated during the semester project; their source files were not retained afterwards and the academic reports and demonstration recordings are preserved as the project record.

## Contents

* [Academic context](#academic-context)
* [Features](#features)
* [Screenshots](#screenshots)
* [Architecture](#architecture)
* [Technology stack](#technology-stack)
* [AI model and dataset](#ai-model-and-dataset)
* [Pronunciation assessment methodology](#pronunciation-assessment-methodology)
* [Android application overview](#android-application-overview)
* [Running the fine tuning script](#running-the-fine-tuning-script)
* [Scope notes](#scope-notes)
* [Documentation](#documentation)
* [Team](#team)
* [References](#references)

## Academic context

A shared semester project for two courses in the Department of Computer Science, Institute of Space Technology (IST), Islamabad, Pakistan, submitted in June 2025:

* **Artificial Intelligence:** dataset preparation, Whisper fine tuning, training analysis and model serving through Flask.
* **Mobile Application Development:** Android interface, Firebase Authentication, audio recording and Retrofit networking.

One integrated application satisfies both courses. The Retrofit to Flask interface is the boundary between the two parts.

## Features

| Feature | Status |
|---|---|
| Email and password sign up and sign in (Firebase Authentication) | Demonstrated |
| Practice screen with a reference sentence and refresh for a new one | Demonstrated |
| Record and stop with the microphone button | Demonstrated |
| Server transcription by fine tuned Whisper small | Demonstrated |
| Score per attempt (fraction of reference words matched) | Demonstrated |
| Word level mistake list ("Expected X, Got Y") | Demonstrated |
| Play Correct Audio (text to speech with gTTS) | Demonstrated |
| Profile: editable name, picture, average practice days, active days, awards area | Demonstrated |
| Phoneme analysis in the scoring stage | Documented in the AI report |
| Database of scores and practice history | Documented in the AI report |

"Demonstrated" means visible in the demonstration recordings; "Documented" means recorded in the academic reports.

## Screenshots

Genuine frames from the demonstration recordings. The test account email has been hidden.

| Welcome | Sign in | Sign up |
|---|---|---|
| <img src="screenshots/welcome-screen.png" width="220"> | <img src="screenshots/sign-in-screen.png" width="220"> | <img src="screenshots/sign-up-screen.png" width="220"> |

| Practice screen | Recording | Results |
|---|---|---|
| <img src="screenshots/practice-screen.png" width="220"> | <img src="screenshots/recording-in-progress.png" width="220"> | <img src="screenshots/pronunciation-results.png" width="220"> |

| Second result example | Profile | Profile after saving name |
|---|---|---|
| <img src="screenshots/pronunciation-results-second-example.png" width="220"> | <img src="screenshots/user-profile.png" width="220"> | <img src="screenshots/user-profile-name-saved.png" width="220"> |

## Architecture

```mermaid
flowchart TB
  subgraph PHONE["Android app (Kotlin, XML)"]
    UI["Practice screen"] --> REC["Audio recording"]
    RES["Results: transcription, score, mistakes"]
  end
  AUTH["Firebase Authentication"]
  subgraph SRV["Flask server, app.py"]
    API["Audio upload endpoint"] --> PRE["FFmpeg conversion, noise handling"]
    PRE --> MOD["Fine tuned Whisper small"] --> CMP["Word comparison, phoneme analysis, score"]
  end
  REC -->|"Retrofit HTTP request with audio"| API
  CMP -->|"Response"| RES
  UI -. "sign in and sign up" .-> AUTH
```

Whisper is too large to run on the phone, so inference runs on the server. Firebase is used only for authentication. A higher resolution version of this diagram, a sequence diagram and a user workflow chart are in [`docs/figures`](docs/figures).

## Technology stack

| Area | Technologies | Evidence |
|---|---|---|
| Mobile | Kotlin, XML layouts (ConstraintLayout), View Binding, MediaRecorder, MediaPlayer, Lottie, Android Studio | MAD report and recordings |
| Networking | Retrofit (client), Flask (server) | AI report |
| AI and ML | Whisper small, Hugging Face Transformers and Datasets, PyTorch, NumPy, Matplotlib | `Model.py` |
| Audio | Librosa (normalisation), FFmpeg via `subprocess`, SoundFile, gTTS | `Model.py` and AI report |
| Data and auth | SpeechOcean762, Firebase Authentication | `Model.py` and recordings |

## AI model and dataset

**Model.** [`openai/whisper-small`](https://huggingface.co/openai/whisper-small) is a pretrained Transformer encoder decoder speech recognition model with about 244 million parameters, trained by OpenAI on about 680,000 hours of weakly supervised audio. The team fine tuned it; the model was not built from scratch.

**Dataset.** [SpeechOcean762](https://huggingface.co/datasets/mispeech/speechocean762) contains 5,000 English utterances from 250 second language speakers (half of them children), annotated by five experts at sentence, word and phoneme level. The data was split 80 percent for training and 20 percent for testing and the sentence `text` field is the transcription target.

**Training configuration (from `Model.py`).**

| Setting | Value |
|---|---|
| Batch size, gradient accumulation | 1, 2 |
| Steps | 3,750 (3 epochs) |
| Learning rate, weight decay | 0.00001, 0.01 (linear decay) |
| Memory saving | Gradient checkpointing, FP16 on GPU |
| Checkpoints | Every 1,875 steps, latest kept |
| Accuracy logging | Training accuracy every 100 steps |
| Measured runtime | 93,260 s (about 25.9 hours) on one local GPU |

**Results (AI report).** Training loss fell from about 2.5 to about 0.05. Training accuracy stayed at about 0.93 while testing accuracy on the held out 20 percent rose from about 0.80 to about 0.90 over training.

<img src="docs/figures/training-loss-from-ai-report.png" width="600">

## Pronunciation assessment methodology

The server transcribes the recording, compares it with the reference sentence word by word and performs phoneme analysis of the spoken words (AI report). In the app:

* **Score** = reference words recognised exactly ÷ number of reference words (2 of 5 gives 0.40; 8 of 10 gives 0.80).
* Mistakes are listed with zero based word positions.
* Words are compared exactly as transcribed, including punctuation.

Word comparison shows whether each word was understood as intended and phoneme analysis looks at the sounds within the words. Standard measures such as Word Error Rate, `WER = (S + D + I) / N` and Character Error Rate are described in the full documentation.

## Android application overview

Documented in the MAD report and visible in the recordings:

* **Splash** for 2.5 seconds, then **Sign In**, with a link to **Sign Up**. Existing sessions skip straight to the practice screen.
* **Practice screen:** reference sentence, microphone toggle, refresh, score ring, mistake list and Play Correct Audio. Microphone permission is requested at runtime.
* **Profile:** picture from gallery, editable name, Log Practice, average practice days, active days and awards.
* Navigation between Home and Profile through header icons.

These details come from the MAD report and the demonstration recordings.

## Running the fine tuning script

The model fine tuning script can be run from this repository.

**Requirements**

* Python 3.10 or newer (the original run used Python 3.13 on Windows)
* An NVIDIA GPU with CUDA is strongly recommended; the original run took about 26 hours
* About 2 GB of disk space for the model and dataset downloads, plus checkpoints
* Internet access to the Hugging Face Hub

**Steps**

```bash
git clone <this repository URL>
cd AI-Pronunciation-Assessment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt  # install a CUDA build of PyTorch first if needed: https://pytorch.org
python Model.py
```

**Outputs:** `./whisper-small-finetune-full/checkpoint-3750` and `training_metrics.png`.

The dependency versions in `requirements.txt` are minimum versions inferred from the APIs used, not the exact original environment and should be verified. FFmpeg is not needed by `Model.py`; it was used by the Flask server.

**Notes for future versions of `Model.py`** (the file is kept as the original project code):

* Masking only the positions beyond each label's true length keeps Whisper's end of text token in the loss.
* The leading start of transcript token can be removed from labels, following the Hugging Face fine tuning recipe.
* The training accuracy callback can compute accuracy batch by batch to use less memory.

## Scope notes

* English read aloud practice; intonation and rhythm were outside the project scope.
* Inference runs on the Flask server rather than on the phone.
* The Android source, `app.py` and the fine tuned checkpoint are kept outside this repository.

## Documentation

* [`docs/Complete-Project-Documentation.pdf`](docs/Complete-Project-Documentation.pdf): full project report with diagrams, results and demonstration screenshots.
* [`docs/figures`](docs/figures): architecture, sequence, workflow and fine tuning diagrams and the training loss plot from the AI report.

## Team

Developed by **Filza Raja**, **Malaika Minhas** and **Menal Shahid**, Department of Computer Science, Institute of Space Technology, Islamabad.

## References

* Radford et al. (2022). Robust Speech Recognition via Large-Scale Weak Supervision. [arXiv:2212.04356](https://arxiv.org/abs/2212.04356)
* Zhang et al. (2021). speechocean762: An Open-Source Non-native English Speech Corpus for Pronunciation Assessment. [arXiv:2104.01378](https://arxiv.org/abs/2104.01378)
* [Hugging Face Transformers](https://huggingface.co/docs/transformers) · [PyTorch](https://pytorch.org) · [librosa](https://librosa.org) · [Flask](https://flask.palletsprojects.com) · [Firebase Authentication](https://firebase.google.com/docs/auth) · [Retrofit](https://square.github.io/retrofit)

The SpeechOcean762 dataset card lists the Apache 2.0 licence; check the dataset terms before redistributing any data.
