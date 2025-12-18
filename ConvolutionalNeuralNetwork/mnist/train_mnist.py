import tensorflow
import numpy as np
from cnn import Network
from conv import Conv
from maxpool import MaxPool2
import pickle
import time

# -----------------------------
# Load MNIST Data
# -----------------------------
(train_images, train_labels), (test_images, test_labels) = tensorflow.keras.datasets.mnist.load_data()

# Use a subset for faster training
train_images = train_images[:2000]
train_labels = train_labels[:2000]

print('Modular MNIST CNN initialized!')

# -----------------------------
# Create a new network instance
# -----------------------------

# Define the layers:
conv1 = Conv(16, kernel_size=3, stride=1, input_channels=1, use_adam=True, activation="relu")
conv2 = Conv(16, kernel_size=3, stride=1, input_channels=16, use_adam=True, activation="relu")
pool1 = MaxPool2()
pool2 = MaxPool2()

layers = [conv1, pool1, conv2, pool2]
net = Network(layers, train_images[0].shape, classes=10)

# -----------------------------
# Training Loop
# -----------------------------

epochs = 1

start_time = time.time()
for epoch in range(epochs):
    print(f'--- Epoch {epoch + 1} ---')
    permutation = np.random.permutation(len(train_images))
    train_images = train_images[permutation]
    train_labels = train_labels[permutation]

    loss = 0
    num_correct = 0
    for i, (im, label) in enumerate(zip(train_images, train_labels)):
        if i % 100 == 99:
            print(f'[Step {i + 1}] Past 100 steps: Average Loss {loss / 100:.3f} | Accuracy: {num_correct}%')
            loss = 0
            num_correct = 0

        l, acc = net.train(im, label, lr=0.005)
        loss += l
        num_correct += acc
end_time = time.time()

# -----------------------------
# Testing Loop
# -----------------------------
print('\n--- Testing the CNN ---')
loss = 0
num_correct = 0
for im, label in zip(test_images, test_labels):
    _, l, acc = net.forward(im, label)
    loss += l
    num_correct += acc

num_tests = len(test_images)
print('Test Loss:', loss / num_tests)
print('Test Accuracy:', num_correct / num_tests)
print('Training Time:', str(end_time - start_time), "seconds")


with open("trained_mnist_sigmoid.pkl", "wb") as f:
    pickle.dump(net, f)