import tensorflow as tf

class Time2Vec(tf.keras.layers.Layer):
    def __init__(self, output_dim=64, **kwargs):
        super().__init__(**kwargs)
        self.output_dim = output_dim
        
    def build(self, input_shape):
        self.w = self.add_weight(shape=(self.output_dim,))
        self.p = self.add_weight(shape=(self.output_dim,))
    
    def call(self, inputs):
        return tf.concat([
            tf.sin(tf.matmul(inputs, self.w) + self.p),
            tf.cos(tf.matmul(inputs, self.w) + self.p)
        ], axis=-1)