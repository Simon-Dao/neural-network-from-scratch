import numpy as np


class Conv:
    """A generalized convolution layer with configurable kernel size and stride,
    with an option to use Adam optimization or standard gradient descent.
    You can choose between 'sigmoid' or 'relu' activation functions.
    """

    def __init__(self, num_filters, kernel_size=3, stride=1, input_channels=1,
                 use_adam=True, activation='sigmoid'):
        self.num_filters = num_filters
        self.kernel_size = kernel_size
        self.stride = stride
        self.input_channels = input_channels
        self.use_adam = use_adam
        self.activation_type = activation.lower()

        # Initialize filters with a variance scaling factor.
        self.filters = np.random.randn(num_filters, input_channels, kernel_size, kernel_size) / (kernel_size ** 2)

        # If using Adam, initialize Adam parameters.
        if self.use_adam:
            self.m = np.zeros_like(self.filters)
            self.v = np.zeros_like(self.filters)
            self.t = 0

    def iterate_regions(self, image):
        h, w, _ = image.shape
        k, s = self.kernel_size, self.stride
        for i in range(0, h - k + 1, s):
            for j in range(0, w - k + 1, s):
                im_region = image[i:(i + k), j:(j + k), :]
                yield im_region, i, j

    def sigmoid(self, x):
        """Applies the sigmoid activation function."""
        return 1 / (1 + np.exp(-x))

    def sigmoid_derivative(self, sigmoid_output):
        """Computes the derivative of the sigmoid function given its output."""
        return sigmoid_output * (1 - sigmoid_output)

    def relu(self, x):
        """Applies the ReLU activation function."""
        return np.maximum(0, x)

    def relu_derivative(self, x):
        """Computes the derivative of the ReLU function.
        Assumes x is the pre-activation input.
        """
        return np.where(x > 0, 1, 0)

    def forward(self, input):
        """Perform a forward pass of the convolution layer and apply the selected activation."""
        self.last_input = input  # Cache input for backpropagation.
        h, w, _ = input.shape
        k, s = self.kernel_size, self.stride
        out_h = (h - k) // s + 1
        out_w = (w - k) // s + 1
        pre_activation = np.zeros((out_h, out_w, self.num_filters))

        # Convolve filters over the input image.
        for im_region, i, j in self.iterate_regions(input):
            region = im_region.transpose(2, 0, 1)[np.newaxis, ...]
            pre_activation[i // s, j // s] = np.sum(region * self.filters, axis=(1, 2, 3))

        # Cache pre-activation values for backpropagation.
        self.last_pre_activation = pre_activation

        # Apply the selected activation function.
        if self.activation_type == 'sigmoid':
            self.last_output = self.sigmoid(pre_activation)
        elif self.activation_type == 'relu':
            self.last_output = self.relu(pre_activation)
        else:
            raise ValueError("Unsupported activation type. Use 'sigmoid' or 'relu'.")

        return self.last_output

    def backprop(self, d_L_d_out, lr, beta1=0.9, beta2=0.999, eps=1e-8):
        """Perform a backward pass through the layer, including the derivative of the selected activation."""
        k, s = self.kernel_size, self.stride

        # Compute derivative based on the chosen activation.
        if self.activation_type == 'sigmoid':
            d_activation = self.sigmoid_derivative(self.last_output)
        elif self.activation_type == 'relu':
            # For ReLU, use the pre-activation values.
            d_activation = self.relu_derivative(self.last_pre_activation)
        else:
            raise ValueError("Unsupported activation type. Use 'sigmoid' or 'relu'.")

        # Adjust the incoming gradient with the activation's derivative.
        d_L_d_pre_activation = d_L_d_out * d_activation

        d_L_d_filters = np.zeros(self.filters.shape)
        h, w, _ = self.last_input.shape
        d_L_d_input = np.zeros(self.last_input.shape)

        # Compute gradients for filters and propagate gradients to the input.
        for im_region, i, j in self.iterate_regions(self.last_input):
            region = im_region.transpose(2, 0, 1)
            for f in range(self.num_filters):
                d_L_d_filters[f] += d_L_d_pre_activation[i // s, j // s, f] * region
                d_L_d_input[i:i + k, j:j + k, :] += d_L_d_pre_activation[i // s, j // s, f] * self.filters[f].transpose(
                    1, 2, 0)

        # Update the filters using Adam or standard gradient descent.
        if self.use_adam:
            self.t += 1
            self.m = beta1 * self.m + (1 - beta1) * d_L_d_filters
            self.v = beta2 * self.v + (1 - beta2) * (d_L_d_filters ** 2)
            m_hat = self.m / (1 - beta1 ** self.t)
            v_hat = self.v / (1 - beta2 ** self.t)
            self.filters -= lr * m_hat / (np.sqrt(v_hat) + eps)
        else:
            self.filters -= lr * d_L_d_filters

        return d_L_d_input