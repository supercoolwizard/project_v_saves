import keras
from keras import ops

from medicai.layers import ViTMLP
from medicai.utils import get_conv_layer


class ViTEncoderBlockCustom(keras.layers.Layer):
    def __init__(
        self,
        num_heads,
        hidden_dim,
        mlp_dim,
        window_size=5,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.window_size = window_size
        
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.key_dim = hidden_dim // num_heads
        self.mlp_dim = mlp_dim

    def window_partition(self, x, window_size):
        # B, D, H, W, C
        B, D, H, W, C = ops.shape(x)[0], ops.shape(x)[1], ops.shape(x)[2], ops.shape(x)[3], ops.shape(x)[4]
        x = ops.reshape(x, (B, D // window_size, window_size, H // window_size, window_size, W // window_size, window_size, C))
        windows = ops.transpose(x, (0, 1, 3, 5, 2, 4, 6, 7))
        windows = ops.reshape(windows, (-1, window_size * window_size * window_size, C))
        return windows

    def window_reverse(self, windows, window_size, D, H, W):
        B = ops.shape(windows)[0] // ((D // window_size) * (H // window_size) * (W // window_size))
        x = ops.reshape(windows, (B, D // window_size, H // window_size, W // window_size, window_size, window_size, window_size, -1))
        x = ops.transpose(x, (0, 1, 4, 2, 5, 3, 6, 7))
        x = ops.reshape(x, (B, D, H, W, -1))
        return x

    def call(self, inputs, training=None):
        # inputs shape is (B, N, C)
        # 1. We need to know the spatial grid shape to partition
        # For 160^3 with depth 4, grid is (10, 10, 10)
        B, N, C = ops.shape(inputs)[0], ops.shape(inputs)[1], ops.shape(inputs)[2]
        s = int(round(float(N)**(1/3))) # Assumes cubic: 10x10x10
        
        shortcut = inputs
        x = self.layer_norm_1(inputs)
        
        # Reshape to 3D for windowing
        x = ops.reshape(x, (-1, s, s, s, C))
        
        # Partition into windows
        x_windows = self.window_partition(x, self.window_size) # (num_windows*B, window_size^3, C)
        
        # Multi-Head Attention within windows
        attn_windows = self.mha(x_windows, x_windows, training=training)
        
        # Reverse windowing
        x = self.window_reverse(attn_windows, self.window_size, s, s, s)
        x = ops.reshape(x, (-1, N, C)) # Back to (B, N, C)
        
        x = self.dropout(x, training=training)
        x = x + shortcut

        # MLP block (Standard)
        y = self.layer_norm_2(x)
        y = self.mlp(y, training=training)
        return x + y