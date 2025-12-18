import numpy as np
import math
import random

class PerceptronLayer:

    def __init__(self, arg1, arg2, learning_rate, transfer_function_name, initialization_method, momentum_method, beta1, beta2):
        self.transfer_function_name = transfer_function_name

        if isinstance(arg1, int) and isinstance(arg2, int):  # Case 1: Random initialization
            self.num_inputs = arg1
            self.num_outputs = arg2
            self.learning_rate = learning_rate
            # He initialization for ReLU
            self.__init_params(initialization_method)

        elif isinstance(arg1, np.ndarray) and isinstance(arg2, np.ndarray):  # Case 2: Predefined weights/biases
            self.weight_matrix = arg1
            self.bias_vector = arg2
            self.num_inputs = self.weight_matrix.shape[1]
            self.num_outputs = self.weight_matrix.shape[0]

        # Caching for backprop
        self.prev_net_input = None
        self.prev_input_vector = None
        self.momentum_method = momentum_method
        self.vw = np.zeros_like(self.weight_matrix)
        self.vb = np.zeros_like(self.bias_vector)
        self.mw = np.zeros_like(self.weight_matrix)
        self.mb = np.zeros_like(self.bias_vector)
        self.b1 = beta1
        self.b2 = beta2
        self.t = 0

    def __init_params(self, initialization_method):
        if initialization_method == "He":
            self.weight_matrix = np.random.randn(self.num_outputs, self.num_inputs) * np.sqrt(2 / self.num_inputs)
            self.bias_vector = 0.01 * np.random.randn(self.num_outputs)
        else:
            # Random Uniform Initialization
            self.weight_matrix = (np.random.rand(self.num_outputs, self.num_inputs) - 0.5)
            self.bias_vector = np.full(self.num_outputs, 0.01)

    def __hardlim(self, n):
        return np.where(n >= 0, 1, 0)

    def __hardlims(self, n):
        return np.where(n >= 0, 1, -1)

    def __logsig(self, n):
        return 1 / (1 + (math.e ** -n))

    def __deriv_logsig(self, n):
        return self.__logsig(n) * (1 - self.__logsig(n))

    def __relu(self, n):
        return np.maximum(0, n)

    def __deriv_relu(self, n):
        return np.where(n > 0, 1, 0)

    def __apply_transfer_function(self, n):
        if self.transfer_function_name == 'Hard Limit':
            return self.__hardlim(n)
        elif self.transfer_function_name == 'Hard Limit Symmetrical':
            return self.__hardlims(n)
        elif self.transfer_function_name == 'Sigmoid':
            return self.__logsig(n)
        elif self.transfer_function_name == 'ReLU':
            return self.__relu(n)

    def forward(self, input_vector):
        net_input = np.dot(self.weight_matrix, input_vector) + self.bias_vector
        self.prev_net_input = net_input
        self.prev_input_vector = input_vector

        # Apply the transfer function element-wise
        return self.__apply_transfer_function(net_input)

    def backward(self, incoming_gradient):
        # Ensure incoming_gradient has the correct shape
        if incoming_gradient.shape != self.prev_net_input.shape:
            raise ValueError(f"Shape mismatch: incoming_gradient has shape {incoming_gradient.shape}, "
                             f"but expected shape is {self.prev_net_input.shape}")

        # Compute the derivative of the transfer function applied to the net input
        if self.transfer_function_name == 'Sigmoid':
            deriv_transfer = self.__deriv_logsig(self.prev_net_input)
        elif self.transfer_function_name == 'ReLU':
            deriv_transfer = self.__deriv_relu(self.prev_net_input)
        else:
            raise ValueError("Unsupported transfer function for backpropagation")

        # Compute the gradient of the loss with respect to the net input (element-wise multiplication)
        k = deriv_transfer * incoming_gradient

        # Compute the gradient of the loss with respect to the weights
        d_out_d_w = np.outer(k, self.prev_input_vector)

        # Compute the gradient of the loss with respect to the biases
        d_out_d_b = k

        # Compute the gradient of the loss with respect to the previous layer's output
        d_out_d_oprev = self.weight_matrix.T @ k

        # Update weights and biases using the learning rate
        self.__apply_momentum(d_out_d_w, d_out_d_b)


        return d_out_d_oprev

    def __apply_momentum(self, d_out_d_w, d_out_d_b):

        if self.momentum_method == "ADAM":
            self.__adam_momentum(d_out_d_w, d_out_d_b)
        elif self.momentum_method == "Momentum":
            self.__momentum(d_out_d_w, d_out_d_b)
        else:
            self.__no_momentum(d_out_d_w, d_out_d_b)

    def __no_momentum(self, d_out_d_w, d_out_d_b):
        self.weight_matrix -= self.learning_rate * d_out_d_w
        self.bias_vector -= self.learning_rate * d_out_d_b

    def __adam_momentum(self, d_out_d_w, d_out_d_b):
        # Typical defaults: beta1=0.9, beta2=0.999, epsilon=1e-8
        eps = 1e-8

        # Increment the time step for bias correction
        self.t += 1

        # Update biased first moment estimate
        self.mw = self.b1 * self.mw + (1.0 - self.b1) * d_out_d_w
        self.mb = self.b1 * self.mb + (1.0 - self.b1) * d_out_d_b

        # Update biased second raw moment estimate
        self.vw = self.b2 * self.vw + (1.0 - self.b2) * (d_out_d_w ** 2)
        self.vb = self.b2 * self.vb + (1.0 - self.b2) * (d_out_d_b ** 2)

        # Compute bias-corrected first moment
        mw_corrected = self.mw / (1.0 - (self.b1 ** self.t))
        mb_corrected = self.mb / (1.0 - (self.b1 ** self.t))

        # Compute bias-corrected second raw moment
        vw_corrected = self.vw / (1.0 - (self.b2 ** self.t))
        vb_corrected = self.vb / (1.0 - (self.b2 ** self.t))

        # Update parameters
        self.weight_matrix -= self.learning_rate * (mw_corrected / (np.sqrt(vw_corrected) + eps))
        self.bias_vector -= self.learning_rate * (mb_corrected / (np.sqrt(vb_corrected) + eps))

    def __momentum(self, d_out_d_w, d_out_d_b):
        self.vw = self.b1 * self.vw + (1 - self.b1) * d_out_d_w
        self.vb = self.b1 * self.vb + (1 - self.b1) * d_out_d_b

        self.weight_matrix -= self.learning_rate * self.vw
        self.bias_vector -= self.learning_rate * self.vb

    def print(self):
        for i in range(self.num_outputs):
            print(self.weight_matrix[i], "weights", "->", "neuron " + str(i + 1), "<-", "bias", self.bias_vector[i])
