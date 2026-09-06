# ResNet18 Face Recognition

A face recognition and verification system built from scratch in PyTorch using a custom ResNet-18 backbone and ArcFace-based metric learning.

The system detects faces, converts them into 512-dimensional embeddings, and compares the embeddings using cosine similarity.

> This repository contains the face recognition component of the IdentitySpace project. The face detector is maintained separately, but its checkpoint is included here so the complete inference pipeline can be run from this repository.

---

## Demo

The application can compare faces from two images or webcam captures and display the detected matches with similarity scores.

<p align="center">
  <img src="images/demo.png" width="900">
</p>

---

## Overview

The recognition pipeline is divided into two stages:

```text
Input Image
     │
     ▼
Custom FPN Face Detector
     │
     ▼
Face Detection
     │
     ▼
Face Crop + Preprocessing
     │
     ▼
128 × 128 Face
     │
     ▼
Custom ResNet18
     │
     ▼
512-D Embedding
     │
     ▼
L2 Normalization
     │
     ▼
Cosine Similarity
     │
     ▼
Face Match
```

The detector handles **where the faces are**.  
The recognition model handles **whether two detected faces are similar**.

---

## Features

- Custom ResNet-18 implemented in PyTorch
- Recognition model trained from scratch
- 512-dimensional face embeddings
- ArcFace-based training
- Semi-hard triplet refinement
- Cosine-similarity based face verification
- Multi-face comparison
- Face-quality filtering
- Webcam input
- Image-to-image comparison
- ROC and threshold evaluation
- Similarity distribution analysis
- t-SNE embedding visualization
- Confusion matrix evaluation
- Separate custom FPN face detector

---

# Model Architecture

## ResNet-18 Recognition Network

The recognition network is a custom ResNet-18 implementation.

```text
128 × 128 RGB Face
        │
        ▼
   7 × 7 Conv
    64 channels
        │
        ▼
     MaxPool
        │
        ▼
 Residual Layer 1
  64 × 2 blocks
        │
        ▼
 Residual Layer 2
 128 × 2 blocks
        │
        ▼
 Residual Layer 3
 256 × 2 blocks
        │
        ▼
 Residual Layer 4
 512 × 2 blocks
        │
        ▼
 Global Average Pool
        │
        ▼
     Dropout
        │
        ▼
 Fully Connected
        │
        ▼
  512-D Embedding
```

The model uses standard residual blocks with two 3 × 3 convolutions and projection shortcuts when the feature-map dimensions change.

The final feature vector is produced using global average pooling followed by a fully connected embedding layer.

---

# Recognition Pipeline

### 1. Face Detection

The input image is passed through the custom FPN face detector.

```text
Input
  ↓
Custom CNN Backbone
  ↓
Feature Pyramid Network
  ↓
Multi-scale Detection Heads
  ↓
Bounding Boxes
```

The detector is trained separately and is included in this repository only as an inference dependency.

See the detector repository:

**Custom-FPN-FaceDetector**

https://github.com/Hello1803/Custom-FPN-FaceDetector

---

### 2. Face Preprocessing

Each detected face is processed before recognition.

```text
Bounding Box
     ↓
Bounding Box Expansion
     ↓
Square Crop
     ↓
Minimum Size Check
     ↓
Sharpness Check
     ↓
RGB Conversion
     ↓
Resize to 128 × 128
```

Current inference settings:

| Parameter | Value |
|---|---:|
| Detector input | 640 × 640 |
| Face margin | 20% |
| Minimum face size | 60 px |
| Minimum sharpness | 50 |
| Recognition input | 128 × 128 |

---

### 3. Embedding Generation

Each processed face is passed through the ResNet-18 model.

```text
Face
 ↓
ResNet18
 ↓
512-D Vector
 ↓
L2 Normalization
 ↓
Face Embedding
```

The resulting embedding is intended to represent identity-related facial features.

---

### 4. Similarity Matching

Two normalized embeddings are compared using cosine similarity.

```text
Embedding A ───────┐
                   ├──► Cosine Similarity ──► Score
Embedding B ───────┘
```

For normalized embeddings:

```text
similarity(A, B) = A · B
```

Higher similarity indicates greater agreement between the two embeddings.

---

# Training

## Dataset

The recognition model was trained using **VGGFace2**.

The project training setup used approximately:

- **189K images**
- **1,378 identities**

The training dataset is not included in this repository.

Users reproducing the training process must obtain the dataset separately and follow its applicable terms of use.

---

## Training Strategy

The recognition model was trained without using a pretrained ResNet backbone.

The main training objective uses ArcFace.

```text
Face Image
    │
    ▼
 ResNet18
    │
    ▼
512-D Embedding
    │
    ▼
 ArcFace
    │
    ▼
Identity Classification
```

ArcFace introduces an angular margin between identities to encourage better separation in the embedding space.

---

## Embedding Refinement

A later refinement stage adds a semi-hard triplet loss to the ArcFace objective.

```text
              512-D Embedding
                     │
           ┌─────────┴─────────┐
           ▼                   ▼
        ArcFace          Semi-Hard Triplet
          Loss                 Loss
           │                   │
           └─────────┬─────────┘
                     ▼
               Final Loss
```

The refinement stage is intended to improve intra-class compactness and inter-class separation in the embedding space.

---

# Training Configuration

| Parameter | Initial Training | Refinement |
|---|---:|---:|
| Backbone | Custom ResNet-18 | Custom ResNet-18 |
| Input | 128 × 128 | 128 × 128 |
| Embedding | 512 | 512 |
| Batch size | 256 | 256 |
| ArcFace scale | 64 | 64 |
| ArcFace margin | 0.35 | 0.50 |
| Optimizer | SGD | SGD |
| Momentum | 0.9 | 0.9 |
| Weight decay | 1e-4 | 1e-3 |
| Scheduler | Cosine Annealing | Cosine Annealing |
| Triplet margin | — | 0.3 |
| Triplet weight | — | 0.1 |

The refinement stage freezes the initial convolution and introduces the semi-hard triplet component after the initial refinement epochs.

---

# Data Augmentation

Training includes augmentations intended to improve robustness to real-world image variation.

The training pipeline uses combinations of:

- Random resized crop
- Horizontal flip
- Color jitter
- Random grayscale
- Gaussian noise
- JPEG compression
- Downscale/upscale augmentation

The downscale/upscale augmentation is particularly useful for simulating the loss of facial detail encountered with low-resolution webcam images.

---

# Evaluation

Several evaluation methods are included to examine both verification performance and the structure of the learned embedding space.

## ROC Curve

<p align="center">
  <img src="evaluation/roc_curve.png" width="650">
</p>

**ROC-AUC: 0.961**

The ROC curve evaluates how well similarity scores separate matching and non-matching face pairs over different thresholds.

---

## Similarity Distribution

<p align="center">
  <img src="evaluation/similarity_distribution.png" width="650">
</p>

The same-identity and different-identity similarity distributions show substantial separation, although some overlap remains.

---

## Accuracy vs Threshold

<p align="center">
  <img src="evaluation/accuracy_vs_threshold.png" width="650">
</p>

The evaluated threshold sweep reaches a best observed accuracy of approximately **92.3%**, around a similarity threshold of approximately **0.20**.

This threshold is specific to the evaluation setup and should not be treated as a universal operating threshold.

---

## t-SNE Embeddings

<p align="center">
  <img src="evaluation/tsne_embeddings.png" width="750">
</p>

The t-SNE projection provides a visual representation of the learned embedding space.

The visible clusters indicate identity-related structure in the evaluated embeddings.

---

## Confusion Matrix

<p align="center">
  <img src="evaluation/confusion_matrix.png" width="500">
</p>

The confusion matrix provides an additional view of the evaluated recognition performance.

---

# Results

| Metric | Result |
|---|---:|
| ROC-AUC | **0.961** |
| Best observed accuracy | **~92.3%** |
| Best observed threshold | **~0.20** |
| Embedding dimension | **512** |
| Input resolution | **128 × 128** |
| Backbone | **Custom ResNet-18** |
| Pretrained backbone | **No** |
| Training dataset | **VGGFace2** |

> Results depend on the evaluation protocol, data distribution, and threshold-selection method. They should not be interpreted as universal production performance.

---

# Application

The repository includes a desktop application for face comparison.

### Input methods

- Select Image 1
- Select Image 2
- Capture Image 1 from webcam
- Capture Image 2 from webcam

### Output

The application displays:

- Detected face crops
- Matching face pairs
- Similarity scores
- Distance values
- Match status

For images containing multiple faces, the system generates embeddings for the detected faces and compares the resulting embeddings.

---

# Repository Structure

ResNet18-Face-Recognition/
│
├── models/
│   ├── face_recognition_v1.pth
│   └── face_detection.pth
│
├── src/
│   ├── model.py
│   ├── face_recog_train.py
│   ├── inference.py
│   └── evaluate.py
│
├── app/
│   └── UI_Cam.py
│
├── evaluation/
│   ├── roc_curve.png
│   ├── similarity_distribution.png
│   ├── accuracy_vs_threshold.png
│   ├── tsne_embeddings.png
│   └── confusion_matrix.png
│
├── images/
│   └── demo.png
│
├── docs/
│   └── architecture.png
│
├── MODEL_CARD.md
├── requirements.txt
├── README.md
├── LICENSE
└── .gitignore

---

# Model Files

## Recognition Model

```text
models/face_recognition_v1.pth
```

Contains the trained ResNet-18 recognition model.

## Face Detection Model

```text
models/face_detection.pth
```

Contains the custom FPN detector required to locate faces before recognition.

The detector is developed as a separate project:

https://github.com/Hello1803/Custom-FPN-FaceDetector

The detector checkpoint is included here so that the recognition repository contains everything required for inference.

---

# Installation

Clone the repository:

```bash
git clone <repository-url>
cd ResNet18-Face-Recognition
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Make sure the model files are present:

```text
models/
├── face_recognition_v1.pth
└── face_detection.pth
```

---

# Inference

The complete inference pipeline requires both checkpoints:

```text
face_detection.pth
        +
face_recognition_v1.pth
        │
        ▼
Face Recognition Pipeline
```

The detector first identifies face regions. The recognition model then generates embeddings for those regions.

---

# Thresholds

The project uses two different types of threshold settings.

### Evaluation threshold

The threshold sweep used for evaluation produced a best observed accuracy around **0.20**.

### Application thresholds

The current application uses:

| Setting | Value |
|---|---:|
| Minimum similarity | 0.30 |
| Accept threshold | 0.65 |
| Reject threshold | 0.80 |

These values serve different purposes and should not be treated as interchangeable.

For deployment, thresholds should be calibrated using data representative of the target environment.

---

# Limitations

The current system has several known limitations.

### Face alignment

The recognition pipeline does not currently use dedicated facial landmarks for geometric alignment.

### Image quality

Performance can degrade with:

- Small faces
- Blur
- Heavy compression
- Poor lighting
- Occlusion
- Large pose variation

### Domain gap

The training data and webcam images can have substantially different characteristics.

This can affect embedding quality and similarity scores.

### Detection dependency

Recognition performance depends on the preceding face detector.

A missed or poorly localized face can lead to a missing or incorrect recognition result.

### Threshold dependence

A threshold that works well on one evaluation set may not work equally well on another dataset or camera environment.

---

# Future Work

Planned improvements include:

- [ ] 5-point facial landmark detection
- [ ] Landmark-based face alignment
- [ ] Improved threshold calibration
- [ ] Identity-specific thresholds
- [ ] Larger verification benchmarks
- [ ] Real-time video recognition
- [ ] Face tracking
- [ ] ONNX export
- [ ] INT8 quantization
- [ ] CPU / edge optimization
- [ ] Mobile deployment

---

# Related Project

## Custom FPN Face Detector

The face detector used by this project is maintained separately.

**Repository:**

https://github.com/Hello1803/Custom-FPN-FaceDetector

The detector provides the face localization stage before the recognition model.

---

# Model Card

Detailed information about the model, training process, evaluation, limitations, privacy considerations, and intended use is available in:

**[MODEL_CARD.md](MODEL_CARD.md)**

---

# 28. Contributors

This project was developed collaboratively.

**Avinash Sharma**
**Kajal Lakra**
**Snehal Tirkey**

- Face detection and system integration
- Evaluation and experimentation
- Recognition pipeline integration
- Face recognition model
- Training and refinement
- Recognition experimentation


---

# References

1. Deng, J., Guo, J., Xue, N., & Zafeiriou, S.  
   **ArcFace: Additive Angular Margin Loss for Deep Face Recognition.** CVPR, 2019.

2. Cao, Q., Shen, L., Xie, W., Parkhi, O. M., & Zisserman, A.  
   **VGGFace2: A Dataset for Recognising Faces across Pose and Age.** FG, 2018.

3. He, K., Zhang, X., Ren, S., & Sun, J.  
   **Deep Residual Learning for Image Recognition.** CVPR, 2016.

---

# License

MIT License
