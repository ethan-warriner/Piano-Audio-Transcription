# Piano-Audio-Transcription

## Context

Automatic Music Transcription (AMT) is the task of extracting symbolic representations of music from raw audio. Many approaches have been developed for AMT for polyphonic music.

Many approaches have been developed for AMT for polyphonic music and can generally be organized into four categories: frame-level, note-level, stream-level, and notation-level. 

This project examines a frame-level approach that estimates the number and pitch of notes simultaneously present in each time frame, using Google Magenta's Onsets and Frames model, trained on the MAESTRO piano dataset, to transcribe raw piano audio into MIDI (Musical Instrument Digital Interface). MIDI is a communication protocol that lets electronic musical instruments, computers, and audio devices exchange performance data. MIDI sends instructions - such as which note to play, how hard it is pressed, and when it starts or stops - rather than actual audio.

Onsets and Frames uses an RCNN architecture to capture patterns in audio over long time spans.

----------------------------------

## Onsets and Frames

The beginning of a piano note has a distinctive strike, and it resonates and slowly fades depending on how hard the note was hit and how long it was held. This gives the model several problems to solve:

| Prediction | What the model looks at |
|------------|-------------------------|
| `Onset` | Exact frame when a piano key is struck |
| `Offset` | Exact frame when a piano key is released |
| `Activation` | Probability that a specific note is active in a given frame |
| `Velocity` | The force at which a key was pressed |

Asking a single model to solve all these problems at once is difficult. Onsets and Frames gets around this by training 4 separate subspecialized networks in parallel. Here's how they did it:

1. A raw piano audio waveform is converted into a log-mel spectrogram, which is a 2D time-frequency representation where frequencies are mapped t the percpetual mel scale and amplitudes are scaled logarithmically (typically in decibels).
2. This spectrogram is then fed into the 4 separate networks, where each network is trained to detect one of the 4 features listed above:
* `Onset`: This network consists of a CNN for detecting patterns in the spectrogram; these patterns are then fed into a BiLSTM layer to look at previous and next frames to gain context, and that output is fed into a dense layer followed by Sigmoid activation to output 88 probabilities for each time frame of the spectrogram. These probabilities represent how likely it is that each note was played.
* `Offset`: This network is the same pipeline as `Onset`, with the main difference being that the output probabilities represent how likely each note was released.
* `Activation`: This network consists of a CNN again for detecting if a note is sounding in the frames, followed by a dense layer and sigmoid. These output probabilities represent how likely each note is active in the frames.
* `Velocity`: This network consists of a CNN followed by a dense layer. It learns weights that indicate how hard a key was pressed.

All 4 networks are trained in parallel.

## Application

## Citations and Acknowledgements

### Onsets and Frames and Supplementary Materials

* Hawthorne, C., Elsen, E., Song, J., Roberts, A., Simon, I., Raffel, C., Engel, J., Oore, S., & Eck, D. (2017). Onsets and Frames: Dual-Objective Piano Transcription. ArXiv. https://arxiv.org/abs/1710.11153
* Hawthorne, C., Stasyuk, A., Roberts, A., Simon, I., Huang, C. Z. A., Dieleman, S., Elsen, E., Engel, J., & Eck, D. (2018). Enabling Factorized Piano Music Modeling and Generation with the MAESTRO Dataset. ArXiv. https://arxiv.org/abs/1810.12247
* The Magenta Authors, "model.py," in magenta, GitHub, 2025. [Online]. Available: https://github.com/magenta/magenta/blob/main/magenta/models/onsets_frames_transcription/model.py

### AI
