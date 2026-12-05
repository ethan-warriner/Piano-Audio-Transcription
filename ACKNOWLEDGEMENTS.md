# Citations and Acknowledgements

## Research

* Benetos, E., Dixon, S., Duan, Z., & Ewert, S. (2019). *Automatic Music Transcription: An Overview*. IEEE Signal Processing Magazine, 36(1), 20-30. https://doi.org/10.1109/MSP.2018.2869928
* Wei, W., & Yoshii, K. (2025). *Efficient transformer-based piano transcription with sparse attention mechanisms*. arXiv. https://doi.org/10.48550/arXiv.2509.09318

## Onsets and Frames and Supplementary Materials

The Onsets and Frames architecture, including the refinements introduced in the MAESTRO paper, the pretrained MAESTRO checkpoint, and the inference implementation, were developed and made publicly available by Google Magenta. 

* Hawthorne, C., Elsen, E., Song, J., Roberts, A., Simon, I., Raffel, C., Engel, J., Oore, S., & Eck, D. (2017). *Onsets and Frames: Dual-Objective Piano Transcription*. arXiv. https://arxiv.org/abs/1710.11153
* Hawthorne, C., Stasyuk, A., Roberts, A., Simon, I., Huang, C. Z. A., Dieleman, S., Elsen, E., Engel, J., & Eck, D. (2018). *Enabling Factorized Piano Music Modeling and Generation with the MAESTRO Dataset*. arXiv. https://arxiv.org/abs/1810.12247
* The Magenta Authors. (n.d.). *model.py* [Source code]. Github. https://github.com/magenta/magenta/blob/main/magenta/models/onsets_franes_transcription/model.py
* The Magenta Authors. (2020). *Onsets and Frames.ipynb* [Source Code]. Google Colab. https://colab.research.google.com/github/MJVNOR/DatasetMidiCorridosTumbadosAcustico/blob/main/Onsets_and_Frames.ipynb

## AI

As the original Onsets and Frames model was published in 2018 and subsequently refined in 2019, its implementation relies on several legacy dependencies that present compatibility issues with modern software environments.

AI assistance was used to resolve compatibility issues between Magenta's legacy dependencies and the current Google Colab environment and to integrate the pretrained model into the application.
