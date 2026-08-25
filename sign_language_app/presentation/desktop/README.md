# Desktop Presentation Layer

The current Tkinter UI will be migrated here only after the frozen engine has
been wrapped behind `RecognitionFacade`.

Presentation code must not depend directly on MediaPipe, PyTorch, joblib,
serving-rule internals, or model artifact paths.
