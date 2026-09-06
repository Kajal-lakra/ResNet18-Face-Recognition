# Model Card — ResNet18 Face Recognition

**Model:** ResNet18 Face Recognition  
**Version:** v1  
**Task:** Face representation and face verification  
**Framework:** PyTorch  
**Backbone:** Custom ResNet-18  
**Embedding size:** 512 dimensions  
**Recognition input:** 128 × 128 RGB  
**Primary training objective:** ArcFace  
**Refinement objective:** ArcFace + semi-hard triplet loss  
**Status:** Research / development

---

## 1. Model Summary

This project implements a face recognition system based on a custom ResNet-18 network trained to produce a 512-dimensional embedding for each face.

The model is designed around **face embeddings rather than direct identity prediction during inference**. A detected face is converted into an embedding, normalized, and compared with another embedding using cosine similarity.

The complete inference pipeline uses two models:

1. A custom FPN-based face detector to locate faces.
2. The ResNet-18 recognition model to generate identity embeddings.

The detector is maintained as a separate project, while its checkpoint is included in this repository so that the recognition application can be run independently.

---

## 2. Intended Use

The model is intended for:

- Face embedding generation
- Pairwise face verification
- Similarity-based face matching
- Research and experimentation
- Evaluation of face representation methods
- Image-based face comparison
- Webcam-based demonstration

The included application can compare faces detected in two images and display the corresponding similarity scores.

---

## 3. Out-of-Scope Use

This model is not intended to be used as a standalone production biometric identification or authentication system.

It should not be used as the sole basis for high-impact decisions involving individuals, including:

- Employment
- Education or admissions
- Financial access
- Law enforcement
- Immigration or border control
- Access to essential services
- Other decisions where an incorrect biometric decision could materially affect a person

Any real-world deployment would require additional validation, security controls, privacy protections, threshold calibration, and testing on representative data.

---

# 4. System Architecture

The recognition repository uses the following pipeline:

<p align="center">
  <img src="images/Architecture.png" width="500">
</p>

The face detector is responsible for localization. The recognition model is responsible for generating the identity representation.

---

# 5. Recognition Model Architecture

The recognition network is a custom implementation of ResNet-18.

```text
Input
128 × 128 × 3
      │
      ▼
7 × 7 Conv
64 channels
      │
      ▼
BatchNorm + ReLU
      │
      ▼
MaxPool
      │
      ▼
Residual Stage 1
64 channels × 2 blocks
      │
      ▼
Residual Stage 2
128 channels × 2 blocks
      │
      ▼
Residual Stage 3
256 channels × 2 blocks
      │
      ▼
Residual Stage 4
512 channels × 2 blocks
      │
      ▼
Global Average Pooling
      │
      ▼
Dropout
      │
      ▼
Fully Connected Layer
      │
      ▼
512-D Embedding
```

Each residual block contains two 3 × 3 convolutions with batch normalization and a residual shortcut. Projection shortcuts are used when the spatial resolution or channel count changes.

The final feature representation is produced by global average pooling followed by a fully connected embedding layer.

---

# 6. Model Configuration

| Component | Configuration |
|---|---|
| Architecture | Custom ResNet-18 |
| Input | 128 × 128 RGB |
| Initial convolution | 7 × 7, 64 channels, stride 2 |
| Residual stages | 64 / 128 / 256 / 512 channels |
| Blocks per stage | 2 |
| Pooling | Adaptive Global Average Pooling |
| Dropout | 0.2 |
| Embedding dimension | 512 |
| Embedding normalization | L2 |
| Recognition comparison | Cosine similarity |
| Pretrained backbone | No |

The backbone was implemented directly in PyTorch rather than using pretrained ResNet weights.

---

# 7. Training

## Initial Training

The initial recognition model was trained using an ArcFace classification objective.

The training configuration included:

| Parameter | Value |
|---|---:|
| Input size | 128 × 128 |
| Batch size | 256 |
| Embedding dimension | 512 |
| ArcFace scale | 64 |
| ArcFace margin | 0.35 |
| Learning rate | 0.05 |
| Momentum | 0.9 |
| Weight decay | 1e-4 |
| Scheduler | Cosine Annealing |
| Epochs | 120 |
| Steps per epoch | 1200 |

The training pipeline uses random resized crops, horizontal flipping, color jitter, random grayscale, tensor conversion, and normalization.

---

# 8. ArcFace Training

ArcFace is used to impose an angular margin between identities during training.

The training flow is:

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
Angular-Margin Classification
    │
    ▼
Cross-Entropy Loss
```

The ArcFace layer normalizes the embeddings and class weights before applying the angular margin and scale.

The ArcFace head is used during training. The identity-classification head is not required when generating embeddings for verification.

---

# 9. Embedding Refinement

A later refinement stage was used to further structure the embedding space.

The refinement model starts from a previously trained recognition checkpoint and introduces a batch semi-hard triplet loss in addition to the ArcFace objective.

```text
                    512-D Embedding
                           │
                ┌──────────┴──────────┐
                │                     │
                ▼                     ▼
             ArcFace            Semi-Hard
               Loss            Triplet Loss
                │                     │
                └──────────┬──────────┘
                           ▼
                     Final Loss
```

The refinement configuration includes:

| Parameter | Value |
|---|---:|
| Input size | 128 × 128 |
| Batch size | 256 |
| Embedding dimension | 512 |
| ArcFace scale | 64 |
| ArcFace margin | 0.5 |
| Learning rate | 0.0008 |
| Momentum | 0.9 |
| Weight decay | 1e-3 |
| Triplet margin | 0.3 |
| Triplet weight | 0.1 |
| Scheduler | Cosine Annealing |
| Refinement epochs | 50 |

The first six refinement epochs use the ArcFace classification loss alone. After that stage, the semi-hard triplet component is incorporated into the training objective.

The implemented loss is:

```text
Loss = ArcFace Loss + 0.1 × 1.2 × Triplet Loss
```

for epochs after the initial refinement stage.

---

# 10. Training Data

The initial recognition training pipeline uses **VGGFace2**.

The refinement pipeline supports combining the previous training data with additional image collections, including:

- `WEBIMG`
- `Custom_dataset`

The refinement loader limits the number of sampled images per identity to 60 when that configuration is enabled.

The datasets themselves are **not included in this repository**.

Anyone reproducing training should obtain the datasets independently and comply with their respective licenses and terms of use.

---

# 11. Data Augmentation

The training pipeline uses image augmentation to improve robustness to variations in real-world inputs.

The implemented augmentation strategies include:

- Random resized crop
- Random horizontal flip
- Color jitter
- Random grayscale
- JPEG compression
- Random downscaling followed by upscaling
- Gaussian noise

The refinement pipeline specifically includes JPEG compression with quality sampled between 60 and 90, random downscaling with a minimum scale of 0.6, and Gaussian noise.

These transformations are intended to expose the model to image-quality variation similar to that encountered in webcam and compressed-image inputs.

---

# 12. Face Preprocessing During Inference

The recognition model does not directly consume arbitrary full-resolution images.

The inference pipeline first detects faces and then prepares each detected face.

```text
Detected Bounding Box
          │
          ▼
Coordinate Restoration
          │
          ▼
Bounding Box Expansion
          │
          ▼
Square Crop
          │
          ▼
Minimum Size Check
          │
          ▼
Sharpness Check
          │
          ▼
RGB Conversion
          │
          ▼
Resize to 128 × 128
          │
          ▼
Embedding Extraction
```

Current inference settings include:

| Parameter | Value |
|---|---:|
| Face margin | 20% |
| Minimum face size | 60 px |
| Minimum sharpness | 50 |
| Recognition input | 128 × 128 |

A Laplacian-based sharpness measure is used to reject sufficiently blurry face crops.

---

# 13. Embedding Generation

For each accepted face crop:

```text
Face Crop
   │
   ▼
ResNet18
   │
   ▼
512-D Vector
   │
   ▼
L2 Normalization
   │
   ▼
Normalized Face Embedding
```

The normalized embedding is used for similarity comparison.

The recognition model therefore produces a reusable representation rather than a fixed list of identity labels.

---

# 14. Face Similarity

Two normalized embeddings are compared using cosine similarity.

For embeddings `A` and `B`:

```text
similarity(A, B) = A · B
```

because the embeddings are L2 normalized.

Higher similarity indicates greater agreement between the two face representations.

---

# 15. Multi-Face Matching

The inference application supports multiple faces in each input image.

For two images, embeddings are generated independently:

```text
Image 1                         Image 2

Face 1 → Embedding 1            Face 1 → Embedding 1
Face 2 → Embedding 2            Face 2 → Embedding 2
Face 3 → Embedding 3            Face 3 → Embedding 3

             │                         │
             └──────────┬──────────────┘
                        ▼
                 Similarity Matrix
                        │
                        ▼
                  Candidate Matches
```

The application evaluates pairwise similarity between the detected faces and displays the resulting matches.

---

# 16. Evaluation

The model was evaluated using several complementary analyses.

## ROC-AUC

**ROC-AUC: 0.961**

The ROC curve evaluates the ability of the similarity score to distinguish matching and non-matching face pairs over a range of thresholds.

The reported AUC of 0.961 indicates strong discrimination on the evaluated data.

---

## Accuracy vs Threshold

The threshold sweep produced a best observed accuracy of approximately:

**92.3%**

The maximum occurred at a similarity threshold of approximately:

**0.20**

This threshold is specific to the evaluation experiment and should not be interpreted as a universal operating point.

---

## Similarity Distribution

The evaluated similarity distributions show a substantial separation between same-identity and different-identity pairs.

There is still overlap between the two distributions, indicating that some face pairs remain difficult to distinguish using embedding similarity alone.

---

## t-SNE Visualization

The t-SNE visualization shows compact clusters for the evaluated identities.

This provides a qualitative view of the structure learned in the embedding space.

t-SNE is used only as a visualization technique and should not be interpreted as a quantitative recognition metric.

---

## Confusion Matrix

The confusion matrix shows strong concentration along the diagonal for the evaluated classification setup.

This provides an additional view of the model's performance on the evaluated identities.

---

# 17. Evaluation Summary

| Metric | Result |
|---|---:|
| Embedding dimension | **512** |
| ROC-AUC | **0.961** |
| Best observed accuracy | **~92.3%** |
| Best observed threshold | **~0.20** |
| Recognition input | **128 × 128** |
| Backbone | **Custom ResNet-18** |
| Pretrained backbone | **No** |

> These results correspond to the evaluation experiment used for this project. They should not be interpreted as universal performance guarantees.

---

# 18. Application Thresholds

The evaluation threshold and the thresholds used by the demonstration application are separate settings.

The evaluation sweep identified approximately **0.20** as the best observed accuracy point.

The current application uses:

| Setting | Value |
|---|---:|
| Minimum similarity | 0.30 |
| Accept threshold | 0.65 |
| Reject threshold | 0.80 |

These values are application-level decision settings and are not claimed to be optimal for every dataset or deployment environment.

For a real deployment, thresholds should be calibrated using data representative of the intended operating conditions.

---

# 19. Model Files

The repository contains two model checkpoints:

```text
models/
├── face_recognition_v1.pth
└── face_detection.pth
```

### `face_recognition_v1.pth`

Contains the trained ResNet-18 recognition model.

### `face_detection.pth`

Contains the custom FPN face detector used to locate faces before recognition.

The detector is maintained separately:

**Custom-FPN-FaceDetector**

`https://github.com/Hello1803/Custom-FPN-FaceDetector`

Including the detector checkpoint in this repository allows the recognition application to be run without requiring a separate model download.

---

# 20. Limitations

## Face Alignment

The current recognition pipeline does not use dedicated facial landmark detection for geometric face alignment.

Landmark-based alignment is planned as a future improvement.

## Image Quality

Recognition performance can degrade when faces are:

- Very small
- Blurry
- Heavily compressed
- Poorly illuminated
- Partially occluded
- Viewed from challenging poses

## Detection Dependency

Recognition quality depends on the quality of the preceding face detector.

A missed detection or poorly localized bounding box can propagate directly into the recognition stage.

## Domain Shift

The model can encounter a domain gap between training images and real webcam images.

Differences in camera characteristics, resolution, lighting, compression, pose, and image quality can affect performance.

## Threshold Dependence

Similarity thresholds depend on the evaluation distribution and intended application.

A threshold that works well for one dataset may not provide the same false-accept or false-reject characteristics on another dataset.

## Evaluation Scope

The reported ROC-AUC and accuracy values represent the evaluated experiment and do not constitute a comprehensive benchmark across demographic groups, camera conditions, or large-scale open-set populations.

---

# 21. Bias and Fairness

Face recognition systems can exhibit performance differences across demographic groups and imaging conditions.

This project does not claim demographic fairness or equal performance across all populations.

The reported evaluation is not a demographic fairness audit.

Before deployment, evaluation should be performed on representative data covering the intended user population and operating environment.

---

# 22. Privacy

Face images and face embeddings can constitute sensitive biometric information.

When using this model with real people's data:

- Obtain appropriate consent where required.
- Minimize collection and retention of biometric data.
- Protect stored face images and embeddings.
- Avoid exposing embeddings through unsecured interfaces.
- Implement appropriate deletion and retention policies.
- Follow applicable privacy and data-protection requirements.

The model should not be used to infer sensitive personal characteristics from facial images.

---

# 23. Security Considerations

The current system does not implement dedicated presentation-attack or liveness detection.

Potential attack scenarios include:

- Printed-photo presentation
- Screen replay
- Synthetic or manipulated images
- Deepfake-based presentation
- Embedding theft
- Threshold manipulation

Consequently, the current implementation should not be treated as a secure authentication mechanism without additional security layers.

---

# 24. Reproducibility

Reproducing the exact reported results requires matching the relevant:

- Dataset
- Identity selection
- Dataset split
- Image preprocessing
- Data augmentation
- Model architecture
- Loss configuration
- Optimizer
- Learning-rate schedule
- Training duration
- Evaluation protocol

Different dataset splits, pair-generation strategies, or threshold-selection procedures can produce different results.

---

# 25. Future Work

Planned improvements include:

- Facial landmark detection
- Landmark-based face alignment
- Improved threshold calibration
- Identity-specific thresholds
- Larger verification benchmarks
- Real-time video recognition
- Face tracking
- ONNX export
- Model quantization
- CPU and edge optimization
- Mobile deployment

---

# 26. Related Repository

## Custom FPN Face Detector

The face detector used in the recognition pipeline is maintained separately.

Repository:

https://github.com/Hello1803/Custom-FPN-FaceDetector

The detector provides the face localization stage before recognition.

---

# 27. References

### ResNet

He, K., Zhang, X., Ren, S., & Sun, J.

**Deep Residual Learning for Image Recognition.**

CVPR, 2016.

### ArcFace

Deng, J., Guo, J., Xue, N., & Zafeiriou, S.

**ArcFace: Additive Angular Margin Loss for Deep Face Recognition.**

CVPR, 2019.

### VGGFace2

Cao, Q., Shen, L., Xie, W., Parkhi, O. M., & Zisserman, A.

**VGGFace2: A Dataset for Recognising Faces across Pose and Age.**

FG, 2018.

---

# 28. Contributors

This project was developed collaboratively.

**Avinash Sharma**, 
**Kajal Lakra** and
**Snehal Tirkey**

- Face detection and system integration
- Evaluation and experimentation
- Recognition pipeline integration
- Face recognition model
- Training and refinement
- Recognition experimentation



---

# 29. License

This project is released under the MIT License.

See `LICENSE` for details.
