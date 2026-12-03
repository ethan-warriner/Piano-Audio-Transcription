# Piano-Audio-Transcription

## Context

Automatic Music Transcription (AMT) is the task of extracting symbolic representations of music from raw audio. Various approaches have been developed for polyphonic music, where multiple notes can be played simultaneously. These approaches can be generally organized into four categories: frame-level, note-level, stream-level, and notation-level transcription.

Piano transcription is considered a challenging task due to its polyphonic nature. Accurate note identification is further complicated by the way note energy decays after an onset, so a transcription model needs to adapt to a note with varying amplitude and harmonics. Developments in deep learning have led to the use of CNNs and RNNs for their ability to capture patterns. CNNs and RNNs are used in tandem to improve the network's performance. 

This project examines Google Magenta's **Onsets and Frames** model, trained on the MAESTRO piano dataset, to transcribe raw piano audio into MIDI (Musical Instrument Digital Interface). The model combines frame-level pitch estimation with onset detection, identifying both which notes are active within each time frame and when individual notes begin. 

MIDI is a standardized communication protocol that allows electronic musical instruments, computers, and other audio devices to exchange musical performance data. Rather than storing actual audio, MIDI represents a performance through instructions describing which notes are played, when they begin and end, and their relative intensity (velocity).

Onsets and Frames employs a recurrent convolutional neural network (RCNN) architecture, combining convolutional neural networks (CNNs) to extract local time-frequency features from audio spectrograms with recurrent neural networks (RNNs) to capture temporal dependencies across consecutive frames. This allows the model to consider both the acoustic characteristics of individual notes and their evolution over time, producing a more accurate representation of the original piano performance.

The purpose of this project is to determine whether Magenta's RCNN approach is more efficient than the more recent transformer-based approach to piano transcription.

## Model Architecture

When a piano key is struck, the resulting sound has a distinctive strike, followed by a period of resonance and gradual decay. The characteristics of this sound depend on how quickly the key was struck, how long it was held, and whether the sustain pedal was engaged. In polyphonic music, these acoustic characteristics overlap as multiple notes are played simultaneously, making transcription more challenging.

This presents the model with several problems to solve:

| Prediction | What the model attempts to identify |
|------------|-------------------------|
| `Onset` | When a particular note begins |
| `Offset` | When a particular note ends |
| `Activation` | Whether a particular note is active within a given time frame |
| `Velocity` | The intensity at which a particular note was struck |

Rather than relying on a single network to independently identify all these characteristics, Onsets and Frames decomposes the problem into four specialized subnetworks, each responsible for extracting different musical information from the audio. These subnetworks operate within a larger recurrent convolutional neural network (RCNN) architecture:

* `Onset`: The Onset network consists of 3 layers: **CNN** &rarr; **BiLSTM** &rarr; **FC + Sigmoid**. A **CNN** extracts local acoustic patterns from the spectrogram associated with the beginning of a piano note. These features are passed into a **bidirectional long short-term memory (BiLSTM)** layer, which incorporates information from both preceding and succeeding frames to establish temporal context. A **fully connected** layer followed by a **sigmoid** activation function produces 88 probabilities per time frame, representing the likelihood that each of the 88 piano notes begins within that frame.
* `Offset`: The Offset network follows the same architectural pipeline as the onset network. However, it specializes in identifying acoustic patterns associated with the end of a note. Its output consists of 88 probabilities per time frame, representing the likelihood that each note has reached its offset. 
* `Activation`: The Activation network (not to be mistaken for activation functions) consists of 2 layers: **CNN** &rarr; **FC + Sigmoid**. A **CNN** extracts acoustic features associated with individual notes, followed by a **fully connected** layer with **sigmoid** activation. Unlike the onset and offset networks, this subnetwork focuses on whether a note is currently sounding rather than when it begins or ends. Its output provides preliminary note activation probabilities.
* `Velocity`: The Velocity network also consists of 2 layers: **CNN** &rarr; **FC**. A **CNN** extracts acoustic features associated with the intensity of a note's initial strike. A **fully** connected layer then produces estimated velocity values for each of the 88 pitches. Unlike the other subnetworks, velocity estimation is a regression problem rather than a classification problem.

The model is pretrained on the MAESTRO (MIDI and Audio Edited for Synchronous Tracks and Organization) piano dataset. It contains over a week of paired audio and MIDI recordings from nine years of International Piano-e-Competition events. The MIDI data includes key strike velocities and sustain pedal positions. 

The model weights and checkpoints are downloaded from GCS (Google Cloud Storage), where Magenta hosts the weights for open-source use. The application downloads these checkpoints so that Magenta's transcription code can access them locally.

More recently, with the rising success of transformers, researchers have started to treat AMT as a sequence-to-sequence problem. Although the transformer-based method has also found success, the authors note that it struggles with compute power requirements. The computational and memory complexity of its self-attention mechanism is quadratic in the input sequence length.

## Application

<p align="center">
  <img width="500" height="400" alt="onsets_frames_architecture" src="https://github.com/user-attachments/assets/b566a282-2861-4ef1-8bb5-febc73f0e8d6" />
</p>

### 1. Gradio input

The user uploads a raw `.wav` file of a piano recording through the Gradio UI. This file is then sent over to Magenta's transcribe function in the Onsets and Frames repository.

### 2. Audio preprocessing

Within the transcription function, the raw piano audio waveform is converted into a log-mel spectrogram, a two-dimensional time-frequency representation in which frequencies are mapped onto the perceptually motivated mel scale and their spectral energy is logarithmically scaled.

The log-mel spectrogram is represented numerically as a tensor. It has dimensions (B, T, 229, 1), where T is the number of time frames (separated by 32 ms), and 229 is the number of Mel-frequency bins.

This representation makes acoustic characteristics, such as note attacks, harmonics, and gradual decay, easier for convolutional neural networks to identify.

### 2. Specialized subnetworks

The same log-mel spectrogram is fed into the four subnetworks noted above. The CNN in each layer converts the spectrogram from (B, T, 229, 1) &rarr; (B, T, 768, 1). The weights for each CNN are different, but they share the same format by expanding the spectrogram to learn broader features in the waveform. Note: The following tensor dimensions exclude the batch and extra-column dimension for visual simplicity.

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

### 3. Onset and offset conditioned frame prediction

The outputs of the onset, offset, and activation subnetworks are concatenated and passed through an additional BiLSTM layer, followed by a fully connected layer with sigmoid activation.

This produces the final frame probabilities, representing the likelihood that each of the 88 piano notes is active within each time frame.

By incorporating onset and offset information, the model can make more informed decisions about whether a note has just begun, is still sounding, or has ended, rather than relying exclusively on acoustic activation patterns.

### 4. MIDI decoding

The onset and final frame probabilities, along with the estimated velocity values, are processed by a decoding algorithm that converts frame-level predictions into discrete musical note events.

Onset predictions determine when a note can begin, frame predictions determine how long it remains active, and velocity predictions determine its intensity. These events are subsequently encoded into a MIDI file representing the original piano performance.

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
