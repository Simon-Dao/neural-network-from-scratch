import numpy as np

class Softmax:
    """
    A standard fully-connected layer with softmax activation.
    """

    def __init__(self, input_len, nodes):
        # Initialize weights with a scaling factor to reduce variance
        self.weights = np.random.randn(input_len, nodes) / input_len
        self.biases = np.zeros(nodes)

    def forward(self, input):
        """
        Performs a forward pass of the softmax layer using the given input.
        Returns a 1d numpy array containing the respective probability values.
        - input can be any array with any dimensions.
        """
        # Save the input shape and flatten the input
        self.last_input_shape = input.shape
        input = input.flatten()
        self.last_input = input

        # Calculate totals: linear combination of input and weights plus biases
        totals = np.dot(input, self.weights) + self.biases

        # Numerical stability: subtract the max from totals
        totals -= np.max(totals)
        self.last_totals = totals

        # Compute softmax
        exp = np.exp(totals)
        return exp / np.sum(exp, axis=0)

    def backprop(self, d_L_d_out, learn_rate):
        """
        Performs a backward pass of the softmax layer.
        Returns the loss gradient for this layer's inputs.
        - d_L_d_out is the loss gradient for this layer's outputs.
        - learn_rate is a float.
        """
        # A small constant to avoid division by zero
        epsilon = 1e-7

        # Loop over each element in the output gradient (only one is non-zero)
        for i, gradient in enumerate(d_L_d_out):
            if gradient == 0:
                continue

            # Recalculate softmax totals from the forward pass
            t_exp = np.exp(self.last_totals)
            S = np.sum(t_exp)

            # Calculate the gradient of the softmax function with respect to totals.
            # Adding epsilon in the denominator for numerical stability.
            d_out_d_t = -t_exp[i] * t_exp / (S ** 2 + epsilon)
            d_out_d_t[i] = t_exp[i] * (S - t_exp[i]) / (S ** 2 + epsilon)

            # Gradients of totals with respect to weights, biases, and inputs
            d_t_d_w = self.last_input
            d_t_d_b = 1
            d_t_d_inputs = self.weights

            # Chain rule: gradient of loss with respect to totals
            d_L_d_t = gradient * d_out_d_t

            # Gradients of loss with respect to weights, biases, and inputs
            d_L_d_w = d_t_d_w[np.newaxis].T @ d_L_d_t[np.newaxis]
            d_L_d_b = d_L_d_t * d_t_d_b
            d_L_d_inputs = d_t_d_inputs @ d_L_d_t

            # Update weights and biases
            self.weights -= learn_rate * d_L_d_w
            self.biases -= learn_rate * d_L_d_b

            # Return the gradient for the inputs (reshaped to the original input shape)
            return d_L_d_inputs.reshape(self.last_input_shape)