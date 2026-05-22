# models/cnn/layers.py

import numpy as np

class DenseLayer:

    def __init__(self, input_dim, output_dim):

        self.weights = np.random.randn(
            input_dim,
            output_dim
        ) * 0.01

        self.bias = np.zeros((1, output_dim))

    def forward(self, x):

        return np.dot(x, self.weights) + self.bias