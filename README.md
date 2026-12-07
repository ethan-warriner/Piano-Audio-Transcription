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

## Comparison with Transformer-Based Approaches

Onsets and Frames uses BiLSTMs, whose computational complexity scales linearly with sequence length, whereas conventional self-attention scales quadratically. However, recurrent layers limit parallelization and may struggle to capture long-range dependencies.

In 2025, researchers at Kyoto University addressed these limitations through sparse attention and hierarchical pooling, achieving more than twice the inference speed of their conventional transformer baseline while incurring minimal loss in transcription accuracy.

While transformers offer a promising alternative, their computational advantages and transcription accuracy depend largely on how their attention mechanisms are designed.

## Setup and Usage

The application runs through Google Colab, so no local installations are required.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](AMT.ipynb)

1. Open the notebook in Google Colab.
2. Select Runtime → Run all.
3. Wait for the dependencies and pretrained MAESTRO checkpoint to download.
4. Open the public Gradio URL generated by the final cell.
5. Upload a piano recording ot select one of the provided demo recordings.
6. Click Transcribe to listen to the predicted audio and download the corresponding MIDI file.

> [!NOTE]
> Initial setup may take several minutes. The final cell must remain running to keep the Gradio interface accessible. A GPU is not required. Recordings are limited to 120 seconds.

## Demo

[![Watch the demo](https://youtube.com)](https://youtu.be/7CI6PIAVhoA)



## Citations and Acknowledgements

See [Acknowledgements](ACKNOWLEDGEMENTS.md)
