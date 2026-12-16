"""Mixed adversarial training: 40% clean, 30% PGD, 30% smoothed PGD per batch."""
import math

import tensorflow as tf
from tensorflow.keras import callbacks, optimizers

from . import config as cfg
from .losses import MarginLoss


class MixedAdversarialTrainer(tf.keras.Model):
    """Wraps a classifier and attacks part of every training batch."""

    def __init__(self, base_model, steps=7):
        super().__init__()
        self.base_model = base_model
        self.steps = steps
        self.loss_tracker = tf.keras.metrics.Mean(name="loss")
        self.acc_tracker = tf.keras.metrics.CategoricalAccuracy(name="accuracy")

    @property
    def metrics(self):
        return [self.loss_tracker, self.acc_tracker]

    def _smooth(self, noise, kernel_size=5):
        """Moving-average smoothing along the time axis."""
        channels = noise.shape[-1]
        kernel = tf.ones((1, kernel_size, channels, 1), dtype=tf.float32) / float(kernel_size)
        pad = kernel_size // 2
        x = tf.expand_dims(noise, axis=1)
        x = tf.pad(x, [[0, 0], [0, 0], [pad, pad], [0, 0]], mode="REFLECT")
        x = tf.nn.depthwise_conv2d(x, kernel, strides=[1, 1, 1, 1], padding="VALID")
        return tf.squeeze(x, axis=1)

    @tf.function
    def _pgd(self, x, y, epsilon, alpha):
        x_adv = x
        for _ in tf.range(self.steps):
            with tf.GradientTape() as tape:
                tape.watch(x_adv)
                loss = self.compute_loss(x=x_adv, y=y, y_pred=self.base_model(x_adv, training=False))
            x_adv = x_adv + alpha * tf.sign(tape.gradient(loss, x_adv))
            x_adv = tf.clip_by_value(x + tf.clip_by_value(x_adv - x, -epsilon, epsilon), 0.0, 1.0)
        return x_adv

    def train_step(self, data):
        x, y = data

        # Attack strength cycles smoothly between 0.01 and 0.05
        step = tf.cast(self.optimizer.iterations, tf.float32)
        cycle = (tf.math.sin(step / 150.0 * math.pi) + 1.0) / 2.0
        epsilon = 0.01 + cycle * 0.04
        alpha = epsilon * 1.5 / tf.cast(self.steps, tf.float32)

        batch_size = tf.shape(x)[0]
        n_clean = tf.cast(tf.cast(batch_size, tf.float32) * 0.40, tf.int32)
        n_pgd = (batch_size - n_clean) // 2
        split = n_clean + n_pgd

        x_clean, x_for_pgd, x_for_band = x[:n_clean], x[n_clean:split], x[split:]
        x_pgd = self._pgd(x_for_pgd, y[n_clean:split], epsilon, alpha)
        noise = self._pgd(x_for_band, y[split:], epsilon, alpha) - x_for_band
        x_band = tf.clip_by_value(x_for_band + self._smooth(noise), 0.0, 1.0)
        x_mixed = tf.concat([x_clean, x_pgd, x_band], axis=0)   # order matches y

        with tf.GradientTape() as tape:
            y_pred = self.base_model(x_mixed, training=True)
            loss = self.compute_loss(x=x_mixed, y=y, y_pred=y_pred)
        variables = self.base_model.trainable_variables
        self.optimizer.apply_gradients(zip(tape.gradient(loss, variables), variables))

        self.loss_tracker.update_state(loss)
        self.acc_tracker.update_state(y, y_pred)
        return {m.name: m.result() for m in self.metrics}

    def test_step(self, data):
        x, y = data
        y_pred = self.base_model(x, training=False)
        self.loss_tracker.update_state(self.compute_loss(x=x, y=y, y_pred=y_pred))
        self.acc_tracker.update_state(y, y_pred)
        return {m.name: m.result() for m in self.metrics}


def train_robust(model, data, steps=7, use_ema=False, epochs=cfg.EPOCHS, batch_size=cfg.BATCH_SIZE):
    """Adversarially train `model` in place and return the training history."""
    trainer = MixedAdversarialTrainer(model, steps=steps)
    ema = {"use_ema": True, "ema_momentum": 0.999} if use_ema else {}
    trainer.compile(
        optimizer=optimizers.AdamW(learning_rate=cfg.LEARNING_RATE,
                                   weight_decay=cfg.WEIGHT_DECAY, **ema),
        loss=MarginLoss())
    one_hot = lambda y: tf.keras.utils.to_categorical(y, cfg.NUM_CLASSES)
    return trainer.fit(
        data.X_train, one_hot(data.y_train),
        validation_data=(data.X_val, one_hot(data.y_val)),
        epochs=epochs, batch_size=batch_size,
        callbacks=[
            callbacks.EarlyStopping(monitor="val_accuracy", mode="max", patience=75,
                                    restore_best_weights=True, verbose=1),
            callbacks.ReduceLROnPlateau(monitor="val_accuracy", mode="max", factor=0.5,
                                        patience=15, min_lr=1e-6, verbose=1),
        ])
