# Dog Vision — Dog Breed Classification 🐕

End-to-end multi-class image classification that identifies **120 dog breeds** from images using **EfficientNetV2B0** transfer learning with TensorFlow/Keras.

## Overview

This project builds a deep learning model to classify dog breeds from the [Dog Breed Identification](https://www.kaggle.com/c/dog-breed-identification) Kaggle competition dataset. It uses transfer learning with a frozen EfficientNetV2B0 backbone, data augmentation, and dropout regularization to achieve strong accuracy across 120 breed classes.

## Project Structure

```
dog_vision/
├── end-to-end-dog-vision-v2.ipynb   # Main notebook (EfficientNetV2B0)
├── end_to_end_dog_vision.ipynb      # Earlier notebook version
├── train_dog_vision.py              # Standalone training script
├── README.md
└── Data/
    ├── labels.csv                   # Image IDs → breed labels
    ├── sample_submission.csv        # Kaggle submission format
    ├── train/                       # Training images (.jpg)
    ├── test/                        # Test images (.jpg)
    ├── models/                      # Saved model checkpoints
    └── logs/                        # TensorBoard logs
```

## Model Architecture

| Component | Detail |
|---|---|
| **Base model** | EfficientNetV2B0 (ImageNet weights, frozen) |
| **Pooling** | GlobalAveragePooling2D |
| **Regularization** | Dropout (0.2) |
| **Output** | Dense — 120 units, softmax activation |
| **Loss** | Categorical cross-entropy |
| **Optimizer** | Adam (lr = 0.001) |

## Key Features

- **Transfer learning** — leverages EfficientNetV2B0 pretrained on ImageNet for feature extraction
- **Data augmentation** — random horizontal flip, rotation (±20°), and zoom (±20%) applied on CPU to avoid GPU converter warnings
- **Early stopping** — monitors validation accuracy with patience of 3 epochs and restores best weights
- **Stratified split** — 80/20 train/validation split stratified by breed for balanced evaluation
- **Optimized data pipeline** — `tf.data` with parallel loading, batching, shuffling, and prefetching

## Requirements

- Python 3.9+
- TensorFlow 2.x (GPU recommended)
- NumPy
- Pandas
- Matplotlib
- scikit-learn

Install dependencies:

```bash
pip install tensorflow numpy pandas matplotlib scikit-learn
```

## Dataset

Download the dataset from the [Dog Breed Identification](https://www.kaggle.com/c/dog-breed-identification) Kaggle competition and place the files in the `Data/` directory:

- `labels.csv` → `Data/labels.csv`
- Training images → `Data/train/`
- Test images → `Data/test/`

## Usage

### Notebook (recommended)

Open and run `end-to-end-dog-vision-v2.ipynb` cell by cell. The notebook covers:

1. **Data preparation** — load labels, build file paths, stratified train/val split
2. **Model building** — EfficientNetV2B0 with dropout
3. **Training** — fit with early stopping
4. **Evaluation** — accuracy/loss curves and sample predictions
5. **Save & reload** — persist model to `.keras` format

### Script

```bash
python train_dog_vision.py
```

## Results

The model produces predictions with per-image confidence scores and visual comparison against ground truth labels (green = correct, red = incorrect).

## License

This project is for educational purposes.
