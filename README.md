# Lab 40: End-to-End Deep Learning Application

## Project Overview
This project implements an end-to-end image classification
application using a Convolutional Neural Network (CNN)
and the CIFAR-10 dataset.

## Objectives
- Select and prepare a real-world image dataset.
- Build a CNN architecture using TensorFlow and Keras.
- Train and evaluate a deep learning model.
- Visualize training accuracy and loss.
- Save and document the trained model.

## Dataset
CIFAR-10 contains 60,000 color images across 10 classes.

- Training subset: 20,000 images
- Testing: 10,000 images
- Image dimensions: 32 x 32 x 3
- Classes: 10

## Technologies
- Python 3
- TensorFlow 2.17
- Keras 3
- NumPy
- Matplotlib
- CNN

## Model Architecture
1. Input layer
2. Convolutional layer (32 filters)
3. Max pooling
4. Convolutional layer (64 filters)
5. Max pooling
6. Flatten layer
7. Dense layer (64 neurons)
8. Softmax output layer (10 classes)

## Training Configuration
- Optimizer: Adam
- Loss: Sparse categorical crossentropy
- Epochs: 10
- Batch size: 128

## Project Files
- cnn.py: Complete training and evaluation script
- cnn.keras: Trained CNN model
- acc.png: Accuracy visualization
- loss.png: Loss visualization
- results.md: Experiment results
- training.log: Training output

## How to Run

```bash
python3 -m venv venv
source venv/bin/activate
pip install tensorflow-cpu==2.17.0 matplotlib==3.9.2
python cnn.py

## Task 4: Upload to public GitHub repository

Repository name:

`end-to-end-cifar10-deep-learning-project`

We'll use your established GitHub SSH workflow.

```bash
set -e
cd ~/dl-project

echo "========== VERIFY GITHUB SSH =========="
ssh -T git@github.com || true

echo
echo "========== INITIALIZE GIT =========="

git init
git branch -M main

cat > .gitignore <<'EOF'
venv/
__pycache__/
*.pyc
.keras/
