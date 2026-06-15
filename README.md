# Sign Language Digit Recognition using CNN

A Convolutional Neural Network (CNN) model trained to classify hand gesture images representing sign language digits (0–9), achieving **98% accuracy** on the test set.

## Overview

This project applies deep learning to computer vision for gesture recognition, a step toward accessibility tools for sign language interpretation. The model takes an image of a hand sign as input and predicts the corresponding digit.

## Features

- Custom CNN architecture for image classification
- Data preprocessing and normalization pipeline
- Data augmentation (rotation, zoom, shift) to improve generalization
- Hyperparameter tuning for optimal performance
- 98% classification accuracy on unseen test data

## Dataset

The model was trained on a labelled sign language digit dataset containing grayscale images of hand gestures across 10 classes (digits 0–9).

## Tech Stack

- Python
- TensorFlow / Keras
- NumPy, Matplotlib
- OpenCV (for preprocessing, if used)

## Model Architecture

- Convolutional layers with ReLU activation
- MaxPooling layers for spatial downsampling
- Dropout layers to prevent overfitting
- Fully connected (Dense) layers
- Softmax output layer (10 classes)

## Results

| Metric | Value |
|--------|-------|
| Test Accuracy | 98% |
| Loss Function | Categorical Cross-Entropy |
| Optimizer | Adam |

## Usage

```bash
# Clone the repository
git clone https://github.com/yourusername/sign-language-digit-recognition.git

# Install dependencies
pip install -r requirements.txt

# Run training
python train.py

# Run inference on a sample image
python predict.py --image path/to/image.jpg
```

## Future Improvements

- Real-time gesture detection via webcam
- Expand to full alphabet sign language recognition
- Deploy as a web app using Flask/Streamlit

## License

This project is licensed under the MIT License.
