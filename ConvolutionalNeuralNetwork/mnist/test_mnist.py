import pickle
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

# Load the network from a filepath
networkPath = 'trained_mnist.pkl'

with open(networkPath, "rb") as f:
    net = pickle.load(f)

# Load MNIST data (we use the test set)
(_, _), (test_images, test_labels) = tf.keras.datasets.mnist.load_data()

# Run predictions on the test set
preds = np.zeros((10,10))
total = test_images.shape[0]
num_c = 0
for image, label in zip(test_images, test_labels):
    pred = net.predict(image)
    preds[label, pred] += 1
    if label == pred:
        num_c += 1

print(num_c / total)

# Plot the confusion matrix using Matplotlib's imshow
plt.figure(figsize=(8, 6))
plt.imshow(preds, interpolation='nearest')
plt.title("Confusion Matrix")
plt.colorbar()
tick_marks = np.arange(10)
plt.xticks(tick_marks, tick_marks)
plt.yticks(tick_marks, tick_marks)
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.show()