# MNIST Digit Classification using CNN

## Overview
This project implements a digit classification pipeline using the MNIST dataset and a Convolutional Neural Network (CNN).

## Dataset
MNIST consists of 28×28 grayscale images of handwritten digits (0–9).

## Approach
- Loaded MNIST using torchvision
- Built a simple CNN with convolution, pooling, and fully connected layers
- Trained the model using cross-entropy loss and Adam optimizer
- Evaluated accuracy on test data
- Implemented a pipeline to predict the digit from an image

## Model Architecture
- Conv2D → ReLU → MaxPooling
- Conv2D → ReLU → MaxPooling
- Fully connected layer for classification

## Results
The model achieves high accuracy on the MNIST test dataset and correctly predicts digits from unseen images.

## Conclusion
This project demonstrates a complete and correct CNN-based image classification pipeline with focus on understanding and correctness.
