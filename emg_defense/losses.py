"""Margin loss used to train all models."""
import tensorflow as tf


@tf.keras.utils.register_keras_serializable()
class MarginLoss(tf.keras.losses.Loss):
    """Margin loss with an optional entropy term (off by default)."""

    def __init__(self, m=0.1, lambda_val=0.5, entropy_weight=0.0, name="margin_loss", **kwargs):
        super().__init__(name=name, **kwargs)
        self.m = m
        self.lambda_val = lambda_val
        self.entropy_weight = entropy_weight

    def call(self, y_true, y_pred):
        present = y_true * tf.square(tf.maximum(0.0, (1.0 - self.m) - y_pred))
        absent = (1.0 - y_true) * tf.square(tf.maximum(0.0, y_pred - self.m))
        margin = tf.reduce_sum(present + self.lambda_val * absent, axis=-1)
        entropy = -tf.reduce_sum(y_pred * tf.math.log(y_pred + 1e-8), axis=-1)
        return tf.reduce_mean(margin) - self.entropy_weight * tf.reduce_mean(entropy)

    def get_config(self):
        config = super().get_config()
        config.update({
            "m": self.m,
            "lambda_val": self.lambda_val,
            "entropy_weight": self.entropy_weight,
        })
        return config
