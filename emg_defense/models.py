"""Hybrid ECA-Transformer and the 1D-CNN and TCN baselines."""
import tensorflow as tf
from tensorflow.keras import layers, models

from . import config as cfg
from .losses import MarginLoss

INPUT_SHAPE = (cfg.WINDOW_SIZE, cfg.NUM_CHANNELS)


# --- Hybrid ECA-Transformer -------------------------------------------------

def eca_block(inputs, k_size=3):
    """Efficient Channel Attention: channel weights without a bottleneck."""
    channels = inputs.shape[-1]
    x = layers.GlobalAveragePooling1D()(inputs)
    x = layers.Reshape((channels, 1))(x)
    x = layers.Conv1D(1, kernel_size=k_size, padding="same", use_bias=False)(x)
    x = layers.Activation("sigmoid")(x)
    x = layers.Reshape((1, channels))(x)
    return layers.Multiply()([inputs, x])


def transformer_encoder(inputs, head_size=64, num_heads=4, ff_dim=128, dropout=0.2):
    """Pre-norm Transformer encoder for long-range temporal dependencies."""
    x = layers.LayerNormalization(epsilon=1e-6)(inputs)
    x = layers.MultiHeadAttention(key_dim=head_size, num_heads=num_heads, dropout=dropout)(x, x)
    attended = layers.Add()([x, inputs])

    x = layers.LayerNormalization(epsilon=1e-6)(attended)
    x = layers.Conv1D(ff_dim, kernel_size=1, activation="swish")(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Conv1D(inputs.shape[-1], kernel_size=1)(x)
    return layers.Add()([x, attended])


def inverted_residual_eca(inputs, filters, kernel_size, expand_channels=64):
    """Inverted residual block: expand, depthwise convolution, ECA, project."""
    x = layers.Conv1D(expand_channels, 1, padding="same")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("swish")(x)

    x = layers.DepthwiseConv1D(kernel_size, padding="same", depth_multiplier=1)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("swish")(x)

    x = eca_block(x)

    x = layers.Conv1D(filters, 1, padding="same")(x)
    x = layers.BatchNormalization()(x)

    shortcut = inputs
    if inputs.shape[-1] != filters:
        shortcut = layers.Conv1D(filters, 1, padding="same")(inputs)
    return layers.Add()([shortcut, x])


def build_eca_transformer(input_shape=INPUT_SHAPE, num_classes=cfg.NUM_CLASSES):
    inputs = layers.Input(shape=input_shape)

    # Six parallel branches: five kernel sizes plus a pooling branch
    branches = [inverted_residual_eca(inputs, filters=16, kernel_size=k) for k in (3, 5, 7, 9, 11)]
    pooled = layers.MaxPooling1D(pool_size=3, strides=1, padding="same")(inputs)
    branches.append(layers.Conv1D(16, 1, padding="same")(pooled))
    x = layers.Concatenate(axis=-1)(branches)

    # Compress in time
    x = layers.SeparableConv1D(64, kernel_size=5, strides=2, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("swish")(x)
    x = layers.MaxPooling1D(pool_size=2, strides=2, padding="same")(x)

    x = transformer_encoder(x)

    x = layers.Flatten()(x)
    outputs = _classification_head(x, num_classes)
    return models.Model(inputs, outputs, name="ECA_Transformer_Xception")


# --- Baselines ---------------------------------------------------------------

def build_cnn_baseline(input_shape=INPUT_SHAPE, num_classes=cfg.NUM_CLASSES):
    """Spatial baseline: a plain three-layer 1D-CNN."""
    inputs = layers.Input(shape=input_shape)
    x = inputs
    for filters in (128, 256):
        x = layers.Conv1D(filters, kernel_size=3, padding="same", activation="swish")(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling1D(pool_size=2)(x)
    x = layers.Conv1D(512, kernel_size=3, padding="same", activation="swish")(x)
    x = layers.BatchNormalization()(x)
    x = layers.GlobalAveragePooling1D()(x)
    outputs = _classification_head(x, num_classes)
    return models.Model(inputs, outputs, name="Heavyweight_CNN")


def build_tcn_baseline(input_shape=INPUT_SHAPE, num_classes=cfg.NUM_CLASSES):
    """Temporal baseline: a TCN with dilated causal convolutions."""
    inputs = layers.Input(shape=input_shape)
    x = layers.Conv1D(128, kernel_size=1, padding="same", activation="swish")(inputs)
    for dilation_rate in (1, 2, 4, 8):
        residual = x
        for _ in range(2):
            x = layers.Conv1D(128, kernel_size=3, padding="causal",
                              dilation_rate=dilation_rate, activation="swish")(x)
            x = layers.BatchNormalization()(x)
            x = layers.Dropout(0.2)(x)
        x = layers.Add()([residual, x])
    x = layers.GlobalAveragePooling1D()(x)
    outputs = _classification_head(x, num_classes)
    return models.Model(inputs, outputs, name="TCN_Baseline")


def _classification_head(x, num_classes):
    x = layers.Dense(1024, activation="swish")(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(256, activation="swish")(x)
    return layers.Dense(num_classes, activation="softmax")(x)


# --- Loading trained weights ---------------------------------------------------

def load_trained_model(path=None, hf_filename=None):
    """Load a .keras file from disk, or download it from Hugging Face."""
    if path is None:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(repo_id=cfg.HF_REPO, filename=hf_filename)
    return tf.keras.models.load_model(path, custom_objects={"MarginLoss": MarginLoss})
