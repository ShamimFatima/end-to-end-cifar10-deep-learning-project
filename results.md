# CIFAR-10 CNN Results

## Dataset
- Dataset: CIFAR-10
- Training images: 20,000
- Testing images: 10,000
- Image dimensions: 32x32 RGB
- Number of classes: 10

## Model
- Architecture: 2 Conv2D layers, MaxPooling, Flatten, Dense
- Parameters: 167,562
- Optimizer: Adam
- Epochs: 10
- Batch size: 128

## Final Performance
- Final training accuracy: 0.6906
- Validation accuracy: 0.6235
- Test accuracy: 0.6235
- Test loss: 1.0926

## Accuracy Graph
![Accuracy](acc.png)

## Loss Graph
![Loss](loss.png)

## Conclusion
The CNN achieved 62.35% test accuracy, exceeding the
laboratory target of 55%. Increasing the training subset
to 20,000 images and training for 10 epochs improved
classification performance.
