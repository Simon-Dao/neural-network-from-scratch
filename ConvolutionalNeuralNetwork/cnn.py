import numpy as np
from conv import Conv
from maxpool import MaxPool2
from softmax import Softmax

class Network:
    def __init__(self, layers, input_shape, classes=0):
        """
        Initializes the network with a list of layers.
        Each layer must implement forward() and backwards().
        """
        self.classes = classes
        self.layers = layers
        # Append a softmax layer. The number of inputs to softmax is inferred
        # by doing a forward pass on a dummy input.
        self.layers.append(Softmax(self.__find_output_size(input_shape), self.classes))

    def __find_output_size(self, input_shape):
        dummy_input = np.zeros(input_shape)
        out = self.forward(dummy_input)
        return out.flatten().shape[0]

    def forward(self, image, label=None):
        """
        Performs a forward pass through all layers.
        - image: a 2D or 3D numpy array.
        - label: if provided, calculates the cross-entropy loss and accuracy.

        Returns:
          If label is provided: (output, loss, accuracy)
          Otherwise: the output from the final layer.
        """
        # Expand dimensions if the image is grayscale (2D)
        if image.ndim == 2:
            image = np.expand_dims(image, axis=-1)
        # Normalize image to [-0.5, 0.5]
        out = (image / 255.0) - 0.5

        # Forward pass through each layer in sequence.
        for layer in self.layers:
            out = layer.forward(out)

        if label is not None:
            # A small epsilon to avoid log(0)
            epsilon = 1e-10
            # Compute cross-entropy loss and accuracy for a given label.
            loss = -np.log(out[label] + epsilon)
            acc = 1 if np.argmax(out) == label else 0
            return out, loss, acc

        return out

    def train(self, image, label, lr=0.005):
        """
        Performs a full training step (forward pass then backpropagation) on one sample.
        - image: a 2D or 3D numpy array.
        - label: the true label as an integer.
        - lr: learning rate.

        Returns:
          (loss, accuracy)
        """
        # Forward pass
        out, loss, acc = self.forward(image, label)

        # A small epsilon to avoid division by zero
        epsilon = 1e-10
        # Initialize gradient on the output layer.
        gradient = np.zeros_like(out)
        gradient[label] = -1 / (out[label] + epsilon)

        # Backpropagate through all layers in reverse order.
        for layer in reversed(self.layers):
            # Some layers (e.g. pooling) may not require a learning rate.
            try:
                gradient = layer.backprop(gradient, lr)
            except TypeError:
                gradient = layer.backprop(gradient)
        return loss, acc

    def predict(self, input):
        """
        Returns the predicted label for a given input.
        """
        out = self.forward(input)
        return np.argmax(out)