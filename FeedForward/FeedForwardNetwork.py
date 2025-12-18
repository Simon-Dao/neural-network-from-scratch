import numpy as np
import math
import random

import numpy as np
from PerceptronLayer import *
from SoftMaxLayer import *

###############################################################################
# 5) FEEDFORWARD NETWORK (Cross-Entropy)
###############################################################################
class FeedForwardNetwork:
    def __init__(self, layer_sizes, learning_rate, transfer_function="ReLU", softmax=False, initialization_method="None", momentum_method="None", beta_1=0.5, beta_2=0.5):
        """
        layer_sizes: e.g. [30, 10, 3]
        """
        self.layers = []
        for i in range(len(layer_sizes) - 1):
            in_size = layer_sizes[i]
            out_size = layer_sizes[i+1]
            self.layers.append(PerceptronLayer(in_size, out_size, learning_rate, transfer_function, initialization_method, momentum_method,beta_1, beta_2))

        if softmax:
            self.layers.append(SoftMaxLayer())

        # Replace the final layer's activation with a linear pass if you prefer
        # but for simplicity, we'll keep ReLU. We'll rely on Softmax afterwards:
        self.lr = learning_rate

    def print(self):
        """Prints the network structure layer by layer."""
        for i, layer in enumerate(self.layers):
            print(f"Layer {i + 1}:")
            layer.print()

    def forward(self, x):
        out = x
        for layer in self.layers:
            out = layer.forward(out)
        return out

    def backward(self, target, output):
        """
        Cross-entropy gradient with final softmax:
        dL/dz = s - t, where s is output (softmax), t is one-hot target
        """

        dLdOut = (output - target)  # cross-entropy simplified gradient

        # Now go through hidden layers in reverse
        grad = dLdOut
        for layer in reversed(self.layers):
            grad = layer.backward(grad)

    def train(self, X, Y, epochs=10):
        for epoch in range(epochs):
            # Shuffle each epoch
            indices = np.arange(len(X))
            np.random.shuffle(indices)

            for i in indices:
                x = X[i]
                y = Y[i]
                out = self.forward(x)
                self.backward(y, out)