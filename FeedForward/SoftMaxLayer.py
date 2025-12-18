import numpy as np
import math
import random

class SoftMaxLayer:

    def forward(self, input):
        input_over_e = np.exp(input - np.max(input))  # Subtract max for numerical stability
        self.output = input_over_e / np.sum(input_over_e)

        return self.output

    def backward(self, d_L_d_pred):
        # d_L_d_pred is the gradient of the loss with respect to the output of the softmax layer
        # We need to compute the gradient of the loss with respect to the input z
        d_pred_d_out = np.diag(self.output) - np.outer(self.output, self.output)
        d_L_d_o = np.dot(d_L_d_pred, d_pred_d_out)

        return d_L_d_o

    def print(self):
        print("Softmax Layer")