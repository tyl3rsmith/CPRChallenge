# CPR-Coach Project

This project focuses on building machine learning models that analyze videos of CPR chest compressions and identify which of 13 technique errors are present.

The project explores four modalities:

1. **RGB Video Classification:** Training a video classification model using RGB frames.
2. **Optical Flow:** Evaluating a pretrained optical flow model to analyze motion between frames.
3. **Pose Estimation:** Evaluating a pretrained pose estimation model to extract body keypoints.
4. **Multimodal Fusion:** Investigating whether combining RGB, optical flow, and pose improves error classification.

The main objective is to build a model that generalizes to videos containing multiple errors and unfamiliar camera angles.

## Documentation

See the [Notion project documentation](https://app.notion.com/p/Evaluating-RGB-Optical-Flow-and-Pose-Based-Models-for-CPR-Error-Detection-42e12189c8608099b587de5e147eb043?source=copy_link) for the methodology, experiments, results, and analysis.

## Dataset

The challenge uses the CPR-Coach dataset. Dataset files and model weights are not included in this repository.
