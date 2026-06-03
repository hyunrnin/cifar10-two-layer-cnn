import numpy as np
from common.layers import SoftmaxWithLoss, Relu, Affine, Convolution, Pooling
from collections import OrderedDict
import pickle


class TwoLayerCNN:
    def __init__(self, input_dim=(3, 32, 32),
                 conv_param={'filter_nums': (10, 15),
                             'filter_size': 3,
                             'pad': 0,
                             'stride': 1},
                 hidden_size=50, output_size=10, weight_init_std=0.01):

        filter_num1 = conv_param['filter_nums'][0]
        filter_num2 = conv_param['filter_nums'][1]
        filter_size = conv_param['filter_size']
        filter_pad = conv_param['pad']
        filter_stride = conv_param['stride']

        input_size = input_dim[1]

        conv_output_size1 = (input_size + 2 * filter_pad - filter_size) // filter_stride + 1
        pool_output_size1 = conv_output_size1 // 2

        conv_output_size2 = (pool_output_size1 + 2 * filter_pad - filter_size) // filter_stride + 1
        pool_output_size2 = conv_output_size2 // 2

        self.params = {}

        self.params['W1'] = weight_init_std * np.random.randn(
            filter_num1, input_dim[0], filter_size, filter_size
        )
        self.params['b1'] = np.zeros(filter_num1)

        self.params['W2'] = weight_init_std * np.random.randn(
            filter_num2, filter_num1, filter_size, filter_size
        )
        self.params['b2'] = np.zeros(filter_num2)

        self.params['W3'] = weight_init_std * np.random.randn(
            filter_num2 * pool_output_size2 * pool_output_size2,
            hidden_size
        )
        self.params['b3'] = np.zeros(hidden_size)

        self.params['W4'] = weight_init_std * np.random.randn(
            hidden_size,
            output_size
        )
        self.params['b4'] = np.zeros(output_size)

        self.layers = OrderedDict()

        self.layers['Conv1'] = Convolution(
            self.params['W1'], self.params['b1'],
            stride=filter_stride,
            pad=filter_pad
        )
        self.layers['Relu1'] = Relu()

        self.layers['Pool1'] = Pooling(
            pool_h=2,
            pool_w=2,
            stride=2
        )

        self.layers['Conv2'] = Convolution(
            self.params['W2'], self.params['b2'],
            stride=filter_stride,
            pad=filter_pad
        )
        self.layers['Relu2'] = Relu()

        self.layers['Pool2'] = Pooling(
            pool_h=2,
            pool_w=2,
            stride=2
        )

        self.layers['Affine1'] = Affine(
            self.params['W3'],
            self.params['b3']
        )
        self.layers['Relu3'] = Relu()

        self.layers['Affine2'] = Affine(
            self.params['W4'],
            self.params['b4']
        )

        self.last_layer = SoftmaxWithLoss()

    def predict(self, x):
        for layer in self.layers.values():
            x = layer.forward(x)
        return x

    def loss(self, x, t):
        y = self.predict(x)
        return self.last_layer.forward(y, t)

    def backward(self, x, t):
        self.loss(x, t)

        dout = self.last_layer.backward(1)

        layers = list(self.layers.values())
        layers.reverse()

        for layer in layers:
            dout = layer.backward(dout)

        grads = {}
        grads['W1'] = self.layers['Conv1'].dW
        grads['b1'] = self.layers['Conv1'].db
        grads['W2'] = self.layers['Conv2'].dW
        grads['b2'] = self.layers['Conv2'].db
        grads['W3'] = self.layers['Affine1'].dW
        grads['b3'] = self.layers['Affine1'].db
        grads['W4'] = self.layers['Affine2'].dW
        grads['b4'] = self.layers['Affine2'].db

        return grads

    def accuracy(self, x, t):
        y = self.predict(x)
        y = np.argmax(y, axis=1)

        if t.ndim != 1:
            t = np.argmax(t, axis=1)

        accuracy = np.sum(y == t) / float(x.shape[0])
        return accuracy

    def save_params(self, file_name="best_model.pkl"):
        with open(file_name, 'wb') as f:
            pickle.dump(self.params, f)

    def load_params(self, file_name="best_model.pkl"):
        with open(file_name, 'rb') as f:
            self.params = pickle.load(f)

        self.layers['Conv1'].W = self.params['W1']
        self.layers['Conv1'].b = self.params['b1']
        self.layers['Conv2'].W = self.params['W2']
        self.layers['Conv2'].b = self.params['b2']
        self.layers['Affine1'].W = self.params['W3']
        self.layers['Affine1'].b = self.params['b3']
        self.layers['Affine2'].W = self.params['W4']
        self.layers['Affine2'].b = self.params['b4']