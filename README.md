# Aircraft Damage Classification using Transfer Learning

This project develops an image classification model to identify different types of aircraft damage. The model uses transfer learning with the VGG16 convolutional neural network pretrained on ImageNet.

The project was originally developed as part of a machine learning course and was reorganized, documented, and extended as a portfolio project.

## Project Objective

The objective is to classify aircraft images into two damage categories:

- Crack
- Dent

The project demonstrates a complete computer vision workflow, including:

- Dataset preparation
- Exploratory data analysis
- Image preprocessing and augmentation
- Transfer learning with VGG16
- Model training
- Performance evaluation
- Confusion matrix and class-specific metrics
- Visualization of prediction examples

## Dataset

The dataset is organized into three subsets:

```text
aircraft_damage_dataset_v1/
├── train/
├── valid/
└── test/
```

Each subset contains separate directories for the available damage categories.

The image dataset is not included in this repository because of its size. It must be downloaded or placed locally inside:

```text
data/aircraft_damage_dataset_v1/
```

## Model Architecture

The classification model uses VGG16 as a pretrained feature extractor.

The main steps are:

1. Load VGG16 with pretrained ImageNet weights.
2. Remove the original classification layer.
3. Freeze the convolutional base.
4. Add fully connected layers for aircraft damage classification.
5. Train the new classification layers using the prepared dataset.

This approach reduces training time and makes it possible to benefit from visual features learned from a much larger image dataset.

## Project Structure

```text
aircraft-damage-classification/
├── data/
│   └── aircraft_damage_dataset_v1/   # Not included in Git
├── notebooks/
│   └── 01_damage_classification.ipynb
├── models/                            # Trained models are ignored
├── .gitignore
├── README.md
└── requirements.txt
```

## Model Evaluation

The model is evaluated on an independent test set using:

- Accuracy
- Precision
- Recall
- F1-score
- Classification report
- Confusion matrix

### Final Results

| Metric | Result |
|---|---:|
| Test accuracy | 0.8200 |
| Precision | 0.8333 |
| Recall | 0.8000 |
| F1-score | 0.8163 |


> The values in this table should be replaced with the results obtained after running the complete notebook.

## Prediction Examples

The notebook displays examples of correctly and incorrectly classified test images. These visualizations help identify situations in which the model performs well and cases in which classification remains difficult.

Some errors may be caused by:

- Small or difficult-to-see damage
- Differences in lighting
- Camera angle
- Image quality
- Visual similarities between damage categories

## Installation

Clone the repository:

```bash
git clone https://github.com/nico89-entropy/aircraft-damage-classification.git
cd aircraft-damage-classification
```

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Start Jupyter Notebook:

```bash
jupyter notebook
```

Then open:

```text
notebooks/01_damage_classification.ipynb
```

## Technologies

- Python
- TensorFlow
- Keras
- NumPy
- Matplotlib
- scikit-learn
- Jupyter Notebook

## Limitations

- The dataset contains a limited number of images.
- The model only recognizes the damage categories used during training.
- Lighting, image quality, and camera angle can affect predictions.
- VGG16 requires more computational resources than some modern architectures.
- The model is an educational prototype and should not replace professional aircraft inspections.

## Future Improvements

Possible extensions include:

- Increasing the number and variety of training images
- Addressing potential class imbalance
- Fine-tuning some of the VGG16 convolutional layers
- Comparing VGG16 with EfficientNet, ResNet, or MobileNet
- Applying object detection to locate damaged regions
- Deploying the model through a simple web application

## Author

**Juan Nicolas Moreno**

- GitHub: [nico89-entropy](https://github.com/nico89-entropy)