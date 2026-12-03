# Piano-Audio-Transcription

## Context

Automatic Music Transcription (AMT) is the task of extracting symbolic representations of music from raw audio. Piano transcription is particularly  challenging due to its polyphonic nature and the way a note's acoustic characteristics change as it gradually decays.

This project examines Google Magenta's **Onsets and Frames** model, pretrained on the MAESTRO dataset, to transcribe raw piano audio into MIDI.

Rather than storing audio itself, MIDI represents a musical performance through instructions describing note pitches, start times, end times, and velocities.

The objective is to examine the effectiveness of Magenta's recurrent convolutional neural network (RCNN) architecture and its computational advantages and limitations relative to transformer-based approaches, whose conventional self-attention mechanism scales quadratically with sequence length.

## Model Architecture

When a piano key is struck, the resulting sound has a distinctive attack, followed by a resonance and gradual decay. Rather than relying on a single network to identify all these characteristics, Onsets and Frames decomposes the problem into four specialized subnetworks: 

| Prediction | Objective |
|------------|-------------------------|
| `Onset` | When a note begins |
| `Offset` | When a note ends |
| `Activation` | Whether a note is currently active |
| `Velocity` | The intensity of a note's initial strike |

The model is pretrained on MAESTRO, a dataset containing over a week of aligned piano audio and MIDI recordings.

## Application

<p align="center">
  <img width="500" height="400" alt="onsets_frames_architecture" src="https://github.com/user-attachments/assets/b566a282-2861-4ef1-8bb5-febc73f0e8d6" />
</p>

### 1. Audio Preprocessing

* The user uploads a `.wav` recording through Gradio
* The waveform is converted into a log-mel spectrogram with dimensions `(B x T x 229 x 1)`.
* Consecutive time frames are spaced 32 ms apart.

### 2. Specialized Subnetworks

Each subnetwork receives the same spectrogram but learns different acoustic features through independently trained weights.

<table>
  <thead>
    <tr>
      <th>Branch</th>
      <th>Layer</th>
      <th>Input Shape</th>
      <th>Output Shape</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th rowspan="3">Onsets</th>
      <td>CNN</td>
      <td>(T x 229)</td>
      <td>(T x 768)</td>
    </tr>
    <tr>
      <td>BiLSTM</td>
      <td>(T x 768)</td>
      <td>(T x 512)</td>
    </tr>
    <tr>
      <td>FC + Sigmoid</td>
      <td>(T x 512)</td>
      <td>(T x 88)</td>
    </tr>
    <tr>
      <th rowspan="3">Offsets</th>
      <td>CNN</td>
      <td>(T x 229)</td>
      <td>(T x 768)</td>
    </tr>
    <tr>
      <td>BiLSTM</td>
      <td>(T x 768)</td>
      <td>(T x 512)</td>
    </tr>
    <tr>
      <td>FC + Sigmoid</td>
      <td>(T x 512)</td>
      <td>(T x 88)</td>
    </tr>
    <tr>
      <th rowspan="2">Sustained</th>
      <td>CNN</td>
      <td>(T x 229)</td>
      <td>(T x 768)</td>
    </tr>
    <tr>
      <td>FC + Sigmoid</td>
      <td>(T x 768)</td>
      <td>(T x 88)</td>
    </tr>
    <tr>
      <th rowspan="2">Velocity</th>
      <td>CNN</td>
      <td>(T x 229)</td>
      <td>(T x 768)</td>
    </tr>
    <tr>
      <td>FC</td>
      <td>(T x 768)</td>
      <td>(T x 88)</td>
    </tr>
  </tbody>
</table>

* CNNs extract local time-frequency features.
* BiLSTMs incorporate temporal context from preceding and succeeding frames.
* Sigmoid produces independent probabilities for each pitch.
* Velocity estimation is a regression problem.

### 3. Conditioned Frame Prediction

Onset, offset, and preliminary activation probabilities are concatenated:

<table>
  <thead>
    <tr>
      <th>Component</th>
      <th>Input Shape</th>
      <th>Output Shape</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Concatenation</td>
      <td>3 x (T x 88)</td>
      <td>(T x 264)</td>
    </tr>
    <tr>
      <td>BiLSTM</td>
      <td>(T x 264)</td>
      <td>(T x 512)</td>
    </tr>
    <tr>
      <td>FC + Sigmoid</td>
      <td>(T x 512)</td>
      <td>(T x 88)</td>
    </tr>
  </tbody>
</table>

This allows the network to make more informed predictions about note activity by incorporating information about when notes begin and end.

### 4. MIDI decoding

The decoder converts frame-level predictions into discrete musical events:
* Onsets: Determine when notes begin or are struck again.
* Frames: Determine how long notes remain active.
* Velocities: Determine the intensity.
Frame indices are converted into timestamps, and the resulting note events are encoded into a MIDI file.

## Citations and Acknowledgements

### Research

* Benetos, E., Dixon, S., Duan, Z., & Ewert, S. (2019). *Automatic Music Transcription: An Overview*. IEEE Signal Processing Magazine, 36(1), 20-30. https://doi.org/10.1109/MSP.2018.2869928
* Wei, W., & Yoshii, K. (2025). *Efficient transformer-based piano transcription with sparse attention mechanisms*. arXiv. https://doi.org/10.48550/arXiv.2509.09318

### Onsets and Frames and Supplementary Materials

The Onsets and Frames architecture, including the refinements introduced in the MAESTRO paper, the pretrained MAESTRO checkpoint, and the inference implementation, were developed and made publicly available by Google Magenta. 

* Hawthorne, C., Elsen, E., Song, J., Roberts, A., Simon, I., Raffel, C., Engel, J., Oore, S., & Eck, D. (2017). *Onsets and Frames: Dual-Objective Piano Transcription*. arXiv. https://arxiv.org/abs/1710.11153
* Hawthorne, C., Stasyuk, A., Roberts, A., Simon, I., Huang, C. Z. A., Dieleman, S., Elsen, E., Engel, J., & Eck, D. (2018). *Enabling Factorized Piano Music Modeling and Generation with the MAESTRO Dataset*. arXiv. https://arxiv.org/abs/1810.12247
* The Magenta Authors. (n.d.). *model.py* [Source code]. Github. https://github.com/magenta/magenta/blob/main/magenta/models/onsets_franes_transcription/model.py
* The Magenta Authors. (2020). *Onsets and Frames.ipynb* [Source Code]. Google Colab. https://colab.research.google.com/github/MJVNOR/DatasetMidiCorridosTumbadosAcustico/blob/main/Onsets_and_Frames.ipynb

### AI

As the original Onsets and Frames model was published in 2018 and subsequently refined in 2019, its implementation relies on several legacy dependencies that present compatibility issues with modern software environments.

AI assistance was used to resolve compatibility issues between Magenta's legacy dependencies and the current Google Colab environment, as well as to integrate the pretrained model into the application.
