import numpy as np


class MaxPool2:
    """
  A Max Pooling layer with a pool size of 2.
  This layer accepts a 3D input (height, width, channels), which is common for outputs of convolutional layers or previous pooling layers.
  """

    def iterate_regions(self, image):
        """
    Generates non-overlapping 2x2 regions from the input image.
    - image is a 3D numpy array with shape (h, w, channels)

    Note: h and w should be evenly divisible by 2.
    """
        h, w, _ = image.shape
        new_h = h // 2
        new_w = w // 2

        for i in range(new_h):
            for j in range(new_w):
                # Extract a 2x2 region across all channels.
                im_region = image[(i * 2):(i * 2 + 2), (j * 2):(j * 2 + 2), :]
                yield im_region, i, j

    def forward(self, input):
        """
    Performs a forward pass of the max pooling layer.
    Returns a 3D numpy array with shape (h/2, w/2, channels).
    - input is a 3D numpy array with shape (h, w, channels)
    """
        self.last_input = input
        h, w, num_channels = input.shape
        output = np.zeros((h // 2, w // 2, num_channels))

        for im_region, i, j in self.iterate_regions(input):
            # For each 2x2 region, take the maximum value in each channel.
            output[i, j] = np.amax(im_region, axis=(0, 1))

        return output

    def backprop(self, d_L_d_out):
        """
    Performs a backward pass of the max pooling layer.
    Returns the gradient of the loss with respect to the input of this layer.
    - d_L_d_out is a 3D numpy array with shape (h/2, w/2, channels) representing the loss gradient for this layer's outputs.
    """
        d_L_d_input = np.zeros(self.last_input.shape)

        for im_region, i, j in self.iterate_regions(self.last_input):
            h, w, channels = im_region.shape
            # Find the max value in each channel from the forward pass.
            amax = np.amax(im_region, axis=(0, 1))

            for i2 in range(h):
                for j2 in range(w):
                    for ch in range(channels):
                        # If this pixel was the max value, pass the gradient through.
                        if im_region[i2, j2, ch] == amax[ch]:
                            d_L_d_input[i * 2 + i2, j * 2 + j2, ch] = d_L_d_out[i, j, ch]

        return d_L_d_input