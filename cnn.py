import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import keras
from keras import layers
from keras.datasets import cifar10

print("========== LOADING CIFAR-10 DATASET ==========")

(x_train, y_train), (x_test, y_test) = cifar10.load_data()

x_train, y_train = x_train[:20000], y_train[:20000]

x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

print("Training data:", x_train.shape)
print("Testing data:", x_test.shape)

print("\n========== BUILDING CNN MODEL ==========")

model = keras.Sequential([
    keras.Input(shape=(32, 32, 3)),
    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(64, activation="relu"),
    layers.Dense(10, activation="softmax")
])

model.summary()

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("\n========== TRAINING MODEL ==========")

history = model.fit(
    x_train,
    y_train,
    epochs=10,
    batch_size=128,
    validation_data=(x_test, y_test),
    verbose=1
)

print("\n========== MODEL EVALUATION ==========")

test_loss, test_acc = model.evaluate(
    x_test, y_test, verbose=0
)

print("Test accuracy:", test_acc)
print("Test loss:", test_loss)

model.save("cnn.keras")

print("\n========== GENERATING RESULTS REPORT ==========")

with open("results.md", "w") as f:
    f.write("# CIFAR-10 CNN Results\n\n")
    f.write("- Dataset: CIFAR-10\n")
    f.write("- Training images: 20,000\n")
    f.write("- Testing images: 10,000\n")
    f.write("- Model: 2 Conv2D layers, MaxPooling, Dense layers\n")
    f.write("- Epochs: 10\n")
    f.write("- Optimizer: Adam\n")
    f.write(f"- Final training accuracy: {history.history['accuracy'][-1]:.4f}\n")
    f.write(f"- Test accuracy: {test_acc:.4f}\n")
    f.write(f"- Test loss: {test_loss:.4f}\n\n")
    f.write("## Accuracy Graph\n\n![Accuracy](acc.png)\n\n")
    f.write("## Loss Graph\n\n![Loss](loss.png)\n")

print("\n========== GENERATING GRAPHS ==========")

plt.figure()
plt.plot(history.history["accuracy"])
plt.plot(history.history["val_accuracy"])
plt.title("CNN Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend(["Training", "Validation"])
plt.savefig("acc.png", dpi=150)
plt.close()

plt.figure()
plt.plot(history.history["loss"])
plt.plot(history.history["val_loss"])
plt.title("CNN Model Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend(["Training", "Validation"])
plt.savefig("loss.png", dpi=150)
plt.close()

print("\n========== PROJECT COMPLETED ==========")
print(f"FINAL TEST ACCURACY: {test_acc:.4f}")
