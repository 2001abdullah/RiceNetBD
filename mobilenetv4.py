"""
MobileNetV4 Implementation for Rice Variety Classification
Based on the paper: MobileNetV4 - Universal Models for the Mobile Ecosystem
Optimized for high accuracy on rice grain classification
"""

import tempfile

import tensorflow as tf
import keras
from keras import layers, Model

# Keras' default (0.99) makes the inference-time moving averages lag far
# behind the weights on a small dataset, so validation swings wildly
BN_MOMENTUM = 0.9


@keras.saving.register_keras_serializable(package='RiceNetBD')
class UniversalInvertedBottleneck(layers.Layer):
    """
    Universal Inverted Bottleneck (UIB) - Core building block of MobileNetV4
    Flexible block that can operate as:
    - Inverted Residual Block (IRB)
    - ConvNext block
    - Extra Depthwise (ExtraDW)
    """
    def __init__(self,
                 input_filters,
                 output_filters,
                 expand_ratio=4,
                 kernel_size=3,
                 stride=1,
                 use_layer_scale=True,
                 use_residual=True,
                 name=None,
                 **kwargs):
        super().__init__(name=name, **kwargs)

        self.input_filters = input_filters
        self.output_filters = output_filters
        self.expand_ratio = expand_ratio
        self.kernel_size = kernel_size
        self.use_residual_arg = use_residual
        self.use_layer_scale_arg = use_layer_scale

        self.use_residual = use_residual and stride == 1 and input_filters == output_filters
        self.stride = stride

        expanded_filters = int(input_filters * expand_ratio)

        # Expansion phase
        self.expand_conv = layers.Conv2D(
            expanded_filters, 1, padding='same', use_bias=False,
            name=f'{name}_expand_conv' if name else None
        )
        self.expand_bn = layers.BatchNormalization(momentum=BN_MOMENTUM, name=f'{name}_expand_bn' if name else None)
        self.expand_act = layers.ReLU(6, name=f'{name}_expand_relu' if name else None)

        # Depthwise convolution
        self.dwconv = layers.DepthwiseConv2D(
            kernel_size, stride, padding='same', use_bias=False,
            name=f'{name}_dwconv' if name else None
        )
        self.dwconv_bn = layers.BatchNormalization(momentum=BN_MOMENTUM, name=f'{name}_dwconv_bn' if name else None)
        self.dwconv_act = layers.ReLU(6, name=f'{name}_dwconv_relu' if name else None)

        # Squeeze-and-Excitation
        self.se = SqueezeExcitation(expanded_filters, name=f'{name}_se' if name else None)

        # Projection phase
        self.project_conv = layers.Conv2D(
            output_filters, 1, padding='same', use_bias=False,
            name=f'{name}_project_conv' if name else None
        )
        self.project_bn = layers.BatchNormalization(momentum=BN_MOMENTUM, name=f'{name}_project_bn' if name else None)

        # Layer scale for training stability (only meaningful on residual branches;
        # on non-residual blocks it would shrink the whole signal by 1e-5)
        self.use_layer_scale = use_layer_scale and self.use_residual
        if self.use_layer_scale:
            self.layer_scale_value = self.add_weight(
                name=f'{name}_layer_scale' if name else 'layer_scale',
                shape=(),
                initializer=keras.initializers.Constant(1e-5),
                trainable=True
            )

    def call(self, inputs, training=False):
        x = inputs

        # Expansion
        x = self.expand_conv(x)
        x = self.expand_bn(x, training=training)
        x = self.expand_act(x)

        # Depthwise
        x = self.dwconv(x)
        x = self.dwconv_bn(x, training=training)
        x = self.dwconv_act(x)

        # SE
        x = self.se(x)

        # Projection
        x = self.project_conv(x)
        x = self.project_bn(x, training=training)

        # Layer scale
        if self.use_layer_scale:
            x = x * tf.cast(self.layer_scale_value, x.dtype)

        # Residual connection
        if self.use_residual:
            x = inputs + x

        return x

    def get_config(self):
        config = super().get_config()
        config.update({
            'input_filters': self.input_filters,
            'output_filters': self.output_filters,
            'expand_ratio': self.expand_ratio,
            'kernel_size': self.kernel_size,
            'stride': self.stride,
            'use_layer_scale': self.use_layer_scale_arg,
            'use_residual': self.use_residual_arg,
        })
        return config


@keras.saving.register_keras_serializable(package='RiceNetBD')
class SqueezeExcitation(layers.Layer):
    """Squeeze-and-Excitation block"""
    def __init__(self, filters, se_ratio=0.25, name=None, **kwargs):
        super().__init__(name=name, **kwargs)
        self.filters = filters
        self.se_ratio = se_ratio
        reduced_filters = max(1, int(filters * se_ratio))

        self.gap = layers.GlobalAveragePooling2D(
            keepdims=True, name=f'{name}_gap' if name else None)
        self.fc1 = layers.Conv2D(
            reduced_filters, 1, activation='relu',
            name=f'{name}_fc1' if name else None)
        self.fc2 = layers.Conv2D(
            filters, 1, activation='sigmoid',
            name=f'{name}_fc2' if name else None)

    def call(self, inputs):
        x = self.gap(inputs)
        x = self.fc1(x)
        x = self.fc2(x)
        return inputs * x

    def get_config(self):
        config = super().get_config()
        config.update({'filters': self.filters, 'se_ratio': self.se_ratio})
        return config


@keras.saving.register_keras_serializable(package='RiceNetBD')
class MobileMQA(layers.Layer):
    """
    Mobile Multi-Query Attention
    Efficient attention mechanism for mobile devices
    """
    def __init__(self, dim, num_heads=8, qkv_bias=False, name=None, **kwargs):
        super().__init__(name=name, **kwargs)
        self.qkv_bias = qkv_bias
        self.num_heads = num_heads
        self.dim = dim
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        # Query, Key, Value projections
        self.qkv = layers.Dense(dim * 3, use_bias=qkv_bias, name=f'{name}_qkv' if name else None)
        self.proj = layers.Dense(dim, name=f'{name}_proj' if name else None)

    def call(self, inputs):
        B = tf.shape(inputs)[0]
        H = tf.shape(inputs)[1]
        W = tf.shape(inputs)[2]
        C = tf.shape(inputs)[3]
        N = H * W

        # Reshape to sequence
        x = tf.reshape(inputs, [B, N, C])

        # QKV projection
        qkv = self.qkv(x)
        qkv = tf.reshape(qkv, [B, N, 3, self.num_heads, self.head_dim])
        qkv = tf.transpose(qkv, [2, 0, 3, 1, 4])
        q, k, v = qkv[0], qkv[1], qkv[2]

        # Attention
        attn = tf.matmul(q, k, transpose_b=True) * self.scale
        attn = tf.nn.softmax(attn, axis=-1)

        # Apply attention to values
        x = tf.matmul(attn, v)
        x = tf.transpose(x, [0, 2, 1, 3])
        x = tf.reshape(x, [B, N, C])

        # Output projection
        x = self.proj(x)

        # Reshape back to spatial
        x = tf.reshape(x, [B, H, W, C])

        return x

    def get_config(self):
        config = super().get_config()
        config.update({'dim': self.dim, 'num_heads': self.num_heads, 'qkv_bias': self.qkv_bias})
        return config


def make_divisible(v, divisor=8, min_value=None):
    """Ensure channels are divisible by 8 for optimal hardware efficiency"""
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


@keras.saving.register_keras_serializable(package='RiceNetBD')
class MobileNetV4(Model):
    """
    MobileNetV4 - Optimized for Rice Variety Classification
    Architecture: Hybrid (Medium size for accuracy-efficiency balance)
    """
    def __init__(self,
                 num_classes=127,
                 input_shape=(224, 224, 3),
                 width_multiplier=1.0,
                 dropout_rate=0.2,
                 include_top=True,
                 name='MobileNetV4',
                 **kwargs):
        super().__init__(name=name, **kwargs)

        self.num_classes = num_classes
        self.input_shape_arg = tuple(input_shape)
        self.width_multiplier = width_multiplier
        self.dropout_rate = dropout_rate
        self.include_top = include_top

        # Stem
        stem_filters = make_divisible(32 * width_multiplier)
        self.stem_conv = layers.Conv2D(
            stem_filters, 3, strides=2, padding='same', use_bias=False, name='stem_conv'
        )
        self.stem_bn = layers.BatchNormalization(momentum=BN_MOMENTUM, name='stem_bn')
        self.stem_act = layers.ReLU(6, name='stem_act')

        # Architecture specification: [expand_ratio, channels, num_blocks, stride, use_attention]
        architecture = [
            # Stage 1
            [2, 48, 2, 2, False],
            # Stage 2
            [4, 80, 3, 2, False],
            # Stage 3
            [4, 160, 4, 2, True],  # Add attention in middle stages
            # Stage 4
            [6, 176, 4, 1, True],  # High expansion for complex features
            # Stage 5
            [6, 304, 1, 2, True],
        ]

        self.blocks = []
        in_channels = stem_filters

        for stage_idx, (expand, out_ch, num_blocks, stride, use_attn) in enumerate(architecture):
            out_channels = make_divisible(out_ch * width_multiplier)

            for block_idx in range(num_blocks):
                block_stride = stride if block_idx == 0 else 1

                # UIB block
                self.blocks.append(
                    UniversalInvertedBottleneck(
                        in_channels,
                        out_channels,
                        expand_ratio=expand,
                        kernel_size=3,
                        stride=block_stride,
                        use_residual=True,
                        name=f'block_s{stage_idx}_b{block_idx}'
                    )
                )

                # Add MQA after some blocks for spatial attention
                if use_attn and block_idx == num_blocks - 1:
                    self.blocks.append(
                        MobileMQA(out_channels, num_heads=8, name=f'mqa_s{stage_idx}')
                    )

                in_channels = out_channels

        # Head
        if include_top:
            self.global_pool = layers.GlobalAveragePooling2D(name='global_pool')

            # Final conv for feature transformation
            self.head_conv = layers.Conv2D(
                1280, 1, padding='same', use_bias=False, name='head_conv'
            )
            self.head_bn = layers.BatchNormalization(momentum=BN_MOMENTUM, name='head_bn')
            self.head_act = layers.ReLU(6, name='head_act')

            self.dropout = layers.Dropout(dropout_rate, name='dropout')
            # Softmax output in float32 (stable under mixed precision; callers expect probabilities)
            self.classifier = layers.Dense(
                num_classes, activation='softmax', dtype='float32', name='classifier'
            )

    def call(self, inputs, training=False):
        # Stem
        x = self.stem_conv(inputs)
        x = self.stem_bn(x, training=training)
        x = self.stem_act(x)

        # Blocks
        for block in self.blocks:
            x = block(x, training=training)

        # Head
        if self.include_top:
            # Reshape for head conv
            x = self.head_conv(x)
            x = self.head_bn(x, training=training)
            x = self.head_act(x)

            x = self.global_pool(x)
            x = self.dropout(x, training=training)
            x = self.classifier(x)

        return x

    def get_config(self):
        return {
            'name': self.name,
            'num_classes': self.num_classes,
            'input_shape': self.input_shape_arg,
            'width_multiplier': self.width_multiplier,
            'dropout_rate': self.dropout_rate,
            'include_top': self.include_top,
        }

    def build_graph(self, input_shape=(224, 224, 3)):
        """Build model graph for summary"""
        x = keras.Input(shape=input_shape)
        return Model(inputs=[x], outputs=self.call(x))


def create_mobilenetv4_model(num_classes=127,
                             input_shape=(224, 224, 3),
                             width_multiplier=1.0,
                             dropout_rate=0.2):
    """
    Create MobileNetV4 model optimized for rice classification

    Args:
        num_classes: Number of rice varieties (default: 127 for BRRI varieties)
        input_shape: Input image shape (H, W, C)
        width_multiplier: Width multiplier for channels
        dropout_rate: Dropout rate before classifier

    Returns:
        Uncompiled Keras model
    """
    model = MobileNetV4(
        num_classes=num_classes,
        input_shape=input_shape,
        width_multiplier=width_multiplier,
        dropout_rate=dropout_rate,
        include_top=True
    )

    # Build model
    model.build_graph(input_shape)

    return model


def create_mobilenetv3_model(num_classes=127,
                             input_shape=(224, 224, 3),
                             dropout_rate=0.2,
                             weights='imagenet'):
    """
    Create an ImageNet-pretrained MobileNetV3-Large classifier.
    No pretrained MobileNetV4 weights exist for Keras, so this is the
    transfer-learning alternative to training MobileNetV4 from scratch.

    Args:
        num_classes: Number of rice varieties
        input_shape: Input image shape (H, W, C)
        dropout_rate: Dropout rate before classifier
        weights: 'imagenet' for pretrained weights, None for random init

    Returns:
        Uncompiled Keras model
    """
    inputs = keras.Input(shape=input_shape)
    # The data pipeline feeds [0, 1]; MobileNetV3's built-in preprocessing expects [0, 255]
    x = layers.Rescaling(255.0, name='to_0_255')(inputs)

    base = keras.applications.MobileNetV3Large(
        input_shape=input_shape,
        include_top=False,
        weights=weights,
        pooling='avg',
        include_preprocessing=True
    )
    # Keras' MobileNetV3 uses momentum 0.999, too slow to track fine-tuning here
    for layer in base.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.momentum = BN_MOMENTUM

    x = base(x)
    x = layers.Dropout(dropout_rate, name='dropout')(x)
    outputs = layers.Dense(
        num_classes, activation='softmax', dtype='float32', name='classifier'
    )(x)

    return Model(inputs, outputs, name='MobileNetV3Large_rice')


def convert_to_tflite(model, input_shape=(224, 224, 3), allow_select_tf_ops=False,
                      build_fn=None):
    """
    Convert a trained model to TensorFlow Lite bytes.

    TFLite cannot convert mixed_float16 graphs, so the model is rebuilt
    under a float32 policy and the trained weights are copied over first.
    build_fn rebuilds a model of the same architecture; MobileNetV4 is
    rebuilt from its config when it is not given.
    """
    policy = keras.mixed_precision.global_policy()
    keras.mixed_precision.set_global_policy('float32')
    try:
        if build_fn is None:
            fp32_model = MobileNetV4.from_config(model.get_config())
        else:
            fp32_model = build_fn()
        fp32_model(tf.zeros((1, *input_shape)), training=False)  # build all weights
        fp32_model.set_weights(model.get_weights())
    finally:
        keras.mixed_precision.set_global_policy(policy)

    # Go through a SavedModel: converting the concrete function directly leaves
    # unfrozen READ_VARIABLE ops that fail at inference time
    with tempfile.TemporaryDirectory() as saved_model_dir:
        fp32_model.export(
            saved_model_dir,
            input_signature=[tf.TensorSpec([1, *input_shape], tf.float32)],
            verbose=False
        )
        converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        if allow_select_tf_ops:
            converter.target_spec.supported_ops = [
                tf.lite.OpsSet.TFLITE_BUILTINS,
                tf.lite.OpsSet.SELECT_TF_OPS
            ]
        return converter.convert()


if __name__ == "__main__":
    # Test model creation
    print("Creating MobileNetV4 model for rice classification...")
    model = create_mobilenetv4_model(num_classes=127)

    # Build and display summary
    model.build((None, 224, 224, 3))
    model.summary()

    # Test forward pass
    dummy_input = tf.random.normal((1, 224, 224, 3))
    output = model(dummy_input, training=False)
    print(f"\nOutput shape: {output.shape}")
    print("Model created successfully!")
