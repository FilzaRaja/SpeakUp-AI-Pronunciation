Project Demo Videos
This folder contains short demonstration recordings of the AI-Powered
Pronunciation Training Application developed as a shared semester
project for the Artificial Intelligence and Mobile Application
Development courses.

The videos document the application's demonstrated user interface and
selected user flows. They should be interpreted as demonstrations of the
recorded build, not as independent verification that every component
described in the project reports was fully integrated or operational.
Demo 1 --- App Navigation and User Interface
File: demo-1.mp4

This recording demonstrates parts of the Android application, including:
- User registration
- The practice interface
- Audio recording controls
- Profile screens
- Practice activity and awards-related screens
Demo 2 --- Pronunciation Assessment Interface
File: demo-2.mp4

This shorter recording demonstrates a pronunciation-practice example,
including:
- Displayed speech transcription
- A pronunciation assessment result
- A displayed score of 0.80 / 1.0
- Word-level differences shown in the interface
The displayed score is included as an example visible in the recording.
It should not be interpreted as a formally measured model-accuracy
result or an overall evaluation metric.
Important Implementation Note
The recordings show selected application screens and interactions. The
Android source archive currently available for review contains some
functionality that is incomplete or uses placeholder behaviour. In
particular, the reviewed HomeActivity.kt contains a randomly generated
score in its model-processing placeholder, and the reviewed Android
source did not establish a verified connection to the Whisper-based
backend.

For that reason, this folder documents what is visible in the recordings
only. It does not claim that the videos prove a fully integrated or
production-ready application.
Viewing the Videos
Place the two video files in this folder using the filenames shown
above:
demos/
├── README.md
├── demo-1.mp4
└── demo-2.mp4
If the original video filenames are different, either rename the files
to match this README or update the filenames above.