import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

class ELM(keras.Model):
    def __init__(self, num_hidden_nodes, activation='relu', kernel_initializer='random_normal', **kwargs):
        super(ELM, self).__init__(**kwargs)
        self.num_hidden_nodes = num_hidden_nodes
        self.activation = keras.activations.get(activation)
        self.kernel_initializer = keras.initializers.get(kernel_initializer)
        self.input_shape_ = None
        self.hidden_weights = None
        self.hidden_biases = None

    def build(self, input_shape):
        self.input_shape_ = input_shape[1:]
        input_dim = np.prod(self.input_shape_)
        self.hidden_weights = self.add_weight(shape=(1800, self.num_hidden_nodes), initializer=self.kernel_initializer, trainable=False, name='hidden_weights')
        self.hidden_biases = self.add_weight(shape=(self.num_hidden_nodes,), initializer='zeros', trainable=False, name='hidden_biases')

    def call(self, inputs):
        reshaped_inputs = tf.reshape(inputs, (-1, np.prod(self.input_shape_)))
        hidden_output = self.activation(tf.matmul(reshaped_inputs, self.hidden_weights) + self.hidden_biases)
        return hidden_output

    def get_config(self):
        config = super(ELM, self).get_config()
        config.update({
            'num_hidden_nodes': self.num_hidden_nodes,
            'activation': self.activation.__name__,
            'kernel_initializer': self.kernel_initializer.__class__.__name__
        })
        return config
