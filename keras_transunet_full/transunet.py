import keras
import numpy as np
from keras import layers, ops
from vit_layers_custom import *

from medicai.layers import ResizingND
from medicai.models.vit.vit_layers import ViTPatchingAndEmbedding
from medicai.utils import (
    DescribeMixin,
    get_act_layer,
    get_conv_layer,
    get_norm_layer,
    registration,
    resolve_encoder,
    validate_activation,
)

from .transunet_layers import LearnableQueries, MaskedCrossAttention


@keras.saving.register_keras_serializable(package="transunet")
@registration.register(name="trans_unet", type="segmentation")
class TransUNet(keras.Model, DescribeMixin):
    """3D or 2D TransUNet model for medical image segmentation.

    This model combines a 3D or 2D CNN encoder with a Vision Transformer
    (ViT) encoder and a hybrid decoder. The CNN extracts multi-scale local features,
    while the ViT captures global context. The decoder upsamples the fused
    features to produce the final segmentation map using a coarse-to-fine
    attention mechanism and U-Net-style skip connections.

    Example:
    >>> from medicai.models import TransUNet
    >>> model = TransUNet(input_shape=(96, 96, 1), encoder_name="densenet121")
    >>> model = TransUNet(input_shape=(96, 96, 96, 1), encoder_name="densenet121")
    """

    ALLOWED_BACKBONE_FAMILIES = ["densenet", "resnet", "efficientnet", "senet", "xception"]

    def __init__(
        self,
        *,
        input_shape=None,
        encoder_name=None,
        encoder=None,
        encoder_depth=4,
        num_classes=1,
        classifier_activation=None,
        num_vit_layers=12,
        num_heads=8,
        num_queries=100,
        embed_dim=512,
        mlp_dim=1024,
        dropout_rate=0.1,
        decoder_activation="leaky_relu",
        decoder_filters=(256, 128, 64, 32, 16),
        name=None,
        **kwargs,
    ):
        """
        Initializes the TransUNet model.

        Args:
            encoder: (Optional) A Keras model to use as the encoder (backbone).
                This argument is intended for passing a custom or pre-trained
                model. If provided, the model must have a `pyramid_outputs` attribute,
                which should be a dictionary of intermediate feature vectors from shallow
                to deep layers (e.g., `'P1'`, `'P2'`, ...).
            encoder_name: (Optional) A string specifying the name of a
                pre-configured backbone from the `medicai.models.list_models()` to use as
                the encoder. This is a convenient option for using a backbone from
                the library without having to instantiate it manually.
            encoder_depth: An integer specifying how many stages of the encoder
                backbone to use. A number of stages used in encoder in range [3, 5].
                Expected available intermediate or pyramid level, P1, P2, ... P5.
                If `encoder_depth=5`, bottleneck key would be P5, and P4...P1 will
                be used for skip connection. If `encoder_depth=4`, bottleneck key
                would be P4, and P3..P1 will be used for skip connection.
                The `encoder_depth` should be in [3, 4, 5]. This can be used to
                reduce the size of the model. Default: 5.
            input_shape (tuple): The shape of the input data. For 2D, it is
                `(height, width, channels)`. For 3D, it is `(depth, height, width, channels)`.
            num_classes (int): The number of segmentation classes.
            num_queries (int, optional): The number of learnable queries used in the
                decoder's attention mechanism. Defaults to 100.
            classifier_activation (str, optional): Activation function for the final
                segmentation head (e.g., 'sigmoid' for binary, 'softmax' for multi-class).
            num_vit_layers (int, optional): The number of transformer encoder blocks
                in the ViT encoder. Defaults to 12.
            num_heads (int, optional): The number of attention heads in the transformer blocks.
                Defaults to 8.
            embed_dim (int, optional): The dimensionality of the token embeddings.
                Defaults to 512.
            mlp_dim (int, optional): The hidden dimension of the MLP in the transformer
                blocks. Defaults to 1024.
            dropout_rate (float, optional): The dropout rate for regularization.
                Defaults to 0.1.
            decoder_activation (str): Controls the use of activation layers in decoder blocks.
                It should the activation string identifier in available in keras.
                Default: 'leaky_relu'
            decoder_filters: The number of filters for the convolutional layers in the
                decoder upsampling path. The number of filters should correspond to
                the `encoder_depth`. Default: [256, 128, 64, 32, 16]
            name (str, optional): The name of the model. Defaults to `TransUNetND`.
        """
        encoder, input_shape = resolve_encoder(
            encoder=encoder,
            encoder_name=encoder_name,
            input_shape=input_shape,
            allowed_families=TransUNet.ALLOWED_BACKBONE_FAMILIES,
        )

        spatial_dims = len(input_shape) - 1

        if not (0 <= dropout_rate <= 1):
            raise ValueError("dropout should be between 0 and 1.")

        # number of classes must be positive.
        if num_classes <= 0:
            raise ValueError(
                f"Number of classes (`num_classes`) must be greater than 0, "
                f"but received {num_classes}."
            )

        # Get CNN feature maps from the encoder.
        inputs = encoder.input
        pyramid_outputs = encoder.pyramid_outputs

        # Determine required pyramid levels dynamically
        required_keys = {f"P{i}" for i in range(1, encoder_depth + 1)}
        available_keys = set(pyramid_outputs.keys())

        # Find missing ones
        missing_keys = required_keys - available_keys
        if missing_keys:
            raise ValueError(
                f"The encoder's `pyramid_outputs` is missing required pyramid levels. "
                f"Missing: {missing_keys}. "
                f"Expected keys (based on encoder_depth={encoder_depth}): {required_keys}, "
                f"but got: {available_keys}"
            )

        if not (3 <= encoder_depth <= 5):
            raise ValueError(f"encoder_depth must be in range [3, 5], but got {encoder_depth}")

        if len(decoder_filters) < encoder_depth:
            raise ValueError(
                f"Length of decoder_filters ({len(decoder_filters)}) must be >= encoder_depth ({encoder_depth})."
            )

        # verify input activation.
        decoder_activation = validate_activation(decoder_activation)
        classifier_activation = validate_activation(classifier_activation)

        # prepare head and skip layers
        sorted_keys = sorted(required_keys, key=lambda x: int(x[1:]))
        final_cnn_feature = pyramid_outputs[sorted_keys[-1]]
        cnn_features = [pyramid_outputs[key] for key in sorted_keys[:-1]]
        decoder_filters = decoder_filters[:encoder_depth]

        # Compute adaptive patch size based on the last CNN feature map
        num_pool_per_axis = [
            int(round(np.log2(i / j)))
            for i, j in zip(input_shape[:-1], final_cnn_feature.shape[1:-1])
        ]
        patch_size = tuple(
            max(1, s // (2**n)) for s, n in zip(final_cnn_feature.shape[1:-1], num_pool_per_axis)
        )

        # Transformer Encoder
        encoded_patches = ViTPatchingAndEmbedding(
            image_size=final_cnn_feature.shape[1:-1],
            patch_size=patch_size,
            hidden_dim=embed_dim,
            num_channels=final_cnn_feature.shape[-1],
            use_class_token=False,
            use_patch_bias=True,
            name="transunet_vit_patching_and_embedding",
        )(final_cnn_feature)

        encoder_output = encoded_patches
        for i in range(num_vit_layers):
            encoder_output = ViTEncoderBlockCustom(
                num_heads=num_heads,
                hidden_dim=embed_dim,
                mlp_dim=mlp_dim,
                dropout_rate=0.,
                name=f"transunet_vit_encoder_block_{i + 1}",
            )(encoder_output)

        # Decoder
        outputs = self.build_decoder(
            encoder_output=encoder_output,
            cnn_features=cnn_features,
            final_cnn_feature=final_cnn_feature,
            num_heads=num_heads,
            embed_dim=embed_dim,
            mlp_dim=mlp_dim,
            dropout_rate=dropout_rate,
            num_classes=num_classes,
            num_queries=num_queries,
            spatial_dims=spatial_dims,
            decoder_filters=decoder_filters,
            decoder_activation=decoder_activation,
        )
        outputs = get_conv_layer(
            spatial_dims=spatial_dims,
            layer_type="conv",
            filters=num_classes,
            kernel_size=1,
            activation=classifier_activation,
            dtype="float32",
            name="final_conv",
        )(outputs)

        super().__init__(
            inputs=inputs, outputs=outputs, name=name or f"TransUNet{spatial_dims}D", **kwargs
        )

        self.num_classes = num_classes
        self.num_queries = num_queries
        self.encoder_name = encoder_name
        self.encoder = encoder
        self.encoder_depth = encoder_depth
        self.classifier_activation = classifier_activation
        self.num_vit_layers = num_vit_layers
        self.num_heads = num_heads
        self.embed_dim = embed_dim
        self.mlp_dim = mlp_dim
        self.dropout_rate = dropout_rate
        self.decoder_activation = decoder_activation
        self.decoder_filters = decoder_filters

    def get_config(self):
        config = {
            "input_shape": self.input_shape[1:],
            "num_classes": self.num_classes,
            "num_queries": self.num_queries,
            "encoder_name": self.encoder_name,
            "encoder_depth": self.encoder_depth,
            "classifier_activation": self.classifier_activation,
            "num_vit_layers": self.num_vit_layers,
            "num_heads": self.num_heads,
            "embed_dim": self.embed_dim,
            "mlp_dim": self.mlp_dim,
            "dropout_rate": self.dropout_rate,
            "decoder_activation": self.decoder_activation,
            "decoder_filters": self.decoder_filters,
        }
        if self.encoder is not None:
            config.update({"encoder": keras.saving.serialize_keras_object(self.encoder)})
        return config

    @classmethod
    def from_config(cls, config):
        if "encoder" in config and isinstance(config["encoder"], dict):
            config["encoder"] = keras.layers.deserialize(config["encoder"])
        return super().from_config(config)

    def build_decoder(
        self,
        encoder_output, # This is the (B, N, C) output from ViT
        cnn_features,   # Skip connections [P1, P2, P3, P4]
        final_cnn_feature, # P5 feature map
        num_heads,
        embed_dim,
        num_classes,
        num_queries, # We will ignore this
        mlp_dim,
        dropout_rate,
        spatial_dims,
        decoder_filters,
        decoder_activation,
    ):
        """
        Fixed build_decoder for Ink Segmentation: 
        Converts Transformer tokens back to a 3D grid and uses 
        High-Resolution Skip Connections.
        """

        # 1. Reshape ViT output back to spatial grid
        # For input 160^3 and depth 5, the bottleneck is 5^3
        # For input 160^3 and depth 4, the bottleneck is 10^3
        grid_shape = final_cnn_feature.shape[1:-1] 
        x = layers.Reshape((*grid_shape, embed_dim), name="vit_to_spatial")(encoder_output)

        # 2. Initial projection to align with decoder filters
        x = get_conv_layer(
            spatial_dims=spatial_dims,
            layer_type="conv",
            filters=decoder_filters[0],
            kernel_size=3,
            padding="same",
            name="decoder_init_conv"
        )(x)

        # 3. Dense Upsampling Loop (The U-Net Path)
        # We iterate through skip connections (P4 -> P1) 
        for i, (skip, filters) in enumerate(
            zip(reversed(cnn_features), decoder_filters[1:]), start=1
        ):
            pyramid_level = len(cnn_features) - i + 1
            
            # Upsample current features
            x = ResizingND(
                scale_factor=2,
                interpolation="trilinear" if spatial_dims == 3 else "bilinear",
                name=f"upsample_p{pyramid_level}"
            )(x)

            # 4. Feature Fusion (Crucial for Ink)
            # Instead of queries, we concatenate the SEResNeXt features 
            # which contain the high-res texture information.
            x = layers.Concatenate(axis=-1, name=f"concat_p{pyramid_level}")([x, skip])
            
            # Refine fused features
            x = get_conv_layer(
                spatial_dims=spatial_dims,
                layer_type="conv",
                filters=filters,
                kernel_size=3,
                padding="same",
                name=f"refine_p{pyramid_level}"
            )(x)
            x = get_act_layer(layer_type=decoder_activation)(x)

        # 5. Final Restoration to Input Resolution
        x = ResizingND(
            scale_factor=2,
            interpolation="trilinear" if spatial_dims == 3 else "bilinear",
            name="final_upsample_to_full_res"
        )(x)

        return x
