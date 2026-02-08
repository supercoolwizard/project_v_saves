import keras
from keras import ops

from medicai.utils import (
    get_conv_layer
)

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


class ViTPatchingAndEmbeddingCustom(keras.layers.Layer):
    """Patches the image (2D or 3D) and embeds the patches.

    Args:
        image_size: tuple. (h, w) for 2D or (d, h, w) for 3D.
        patch_size: tuple. Same length as image_size.
        hidden_dim: int. Dimensionality of the patch embeddings.
        num_channels: int. Number of channels in the input image. Defaults to 3.
        use_class_token: bool. Whether to prepend a CLS token. Defaults to True.
        use_patch_bias: bool. Whether Conv patch projection has bias. Defaults to True.
    """

    def __init__(
        self,
        image_size,
        patch_size,
        hidden_dim,
        num_channels=3,
        use_class_token=True,
        use_patch_bias=True,
        **kwargs,
    ):
        super().__init__(**kwargs)

        self.spatial_dims = len(image_size)  # 2 or 3
        if isinstance(patch_size, int):
            patch_size = (patch_size,) * self.spatial_dims

        grid_size = tuple([s // p for s, p in zip(image_size, patch_size)])
        num_patches = 1
        for dim in grid_size:
            num_patches *= dim
        num_positions = num_patches + 1 if use_class_token else num_patches

        # === Config ===
        self.image_size = image_size
        self.patch_size = patch_size
        self.hidden_dim = hidden_dim
        self.num_channels = num_channels
        self.num_patches = num_patches
        self.num_positions = num_positions
        self.use_class_token = use_class_token
        self.use_patch_bias = use_patch_bias

    def build(self, input_shape):
        if self.use_class_token:
            self.class_token = self.add_weight(
                shape=(1, 1, self.hidden_dim),
                initializer="random_normal",
                name="class_token",
            )

        self.patch_embedding = get_conv_layer(
            self.spatial_dims,
            layer_type="conv",
            filters=self.hidden_dim,
            kernel_size=self.patch_size,
            strides=self.patch_size,
            padding="valid",
            activation=None,
            use_bias=self.use_patch_bias,
            name="patch_embedding",
        )
        self.patch_embedding.build(input_shape)

        self.position_embedding = keras.layers.Embedding(
            self.num_positions,
            self.hidden_dim,
            embeddings_initializer=keras.initializers.RandomNormal(stddev=0.02),
            name="position_embedding",
        )
        self.position_embedding.build((1, self.num_positions))

        self.position_ids = keras.ops.expand_dims(keras.ops.arange(self.num_positions), axis=0)
        self.built = True

    def call(self, inputs):
        # Project patches
        patch_embeddings = self.patch_embedding(inputs)
        embeddings_shape = ops.shape(patch_embeddings)

        # Flatten spatial dimensions → sequence of patches
        patch_embeddings = ops.reshape(
            patch_embeddings, [embeddings_shape[0], -1, embeddings_shape[-1]]
        )

        # Add CLS token if enabled
        if self.use_class_token:
            class_token = ops.tile(self.class_token, (embeddings_shape[0], 1, 1))
            patch_embeddings = ops.concatenate([class_token, patch_embeddings], axis=1)

        # Add positional embeddings
        position_embeddings = self.position_embedding(self.position_ids)
        return ops.add(patch_embeddings, position_embeddings)

    def compute_output_shape(self, input_shape):
        return (
            input_shape[0],
            self.num_positions,
            self.hidden_dim,
        )

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "image_size": self.image_size,
                "patch_size": self.patch_size,
                "hidden_dim": self.hidden_dim,
                "num_channels": self.num_channels,
                "num_patches": self.num_patches,
                "num_positions": self.num_positions,
                "use_class_token": self.use_class_token,
                "use_patch_bias": self.use_patch_bias,
            }
        )
        return config