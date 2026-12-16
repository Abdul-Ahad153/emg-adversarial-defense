"""Six attacks on EMG windows scaled to [0, 1]."""
import numpy as np
import tensorflow as tf
from scipy.signal import butter, filtfilt

from . import config as cfg

ATTACK_NAMES = ("FGSM", "PGD", "MIM", "UAP", "Bandlimited", "Replay")


class EMGAttacker:
    """White-box attacks against one model (replay needs no gradients)."""

    def __init__(self, model, loss_fn=None):
        self.model = model
        self.loss_fn = loss_fn or tf.keras.losses.CategoricalCrossentropy()

    def get_gradient(self, x, y):
        """Gradient of the loss with respect to the input."""
        x = tf.convert_to_tensor(x, dtype=tf.float32)
        y = tf.convert_to_tensor(y, dtype=tf.float32)
        with tf.GradientTape() as tape:
            tape.watch(x)
            loss = self.loss_fn(y, self.model(x))
        return tape.gradient(loss, x)

    @staticmethod
    def _project(x_adv, x, epsilon):
        """Keep the perturbation within epsilon and the signal within [0, 1]."""
        return tf.clip_by_value(x + tf.clip_by_value(x_adv - x, -epsilon, epsilon), 0.0, 1.0)

    def fgsm(self, x, y, epsilon=cfg.ATTACK_EPSILON):
        """Fast Gradient Sign Method: one step."""
        return tf.clip_by_value(x + epsilon * tf.sign(self.get_gradient(x, y)), 0.0, 1.0).numpy()

    def pgd(self, x, y, epsilon=cfg.ATTACK_EPSILON, alpha=cfg.ATTACK_ALPHA,
            iterations=cfg.ATTACK_ITERATIONS):
        """Projected Gradient Descent: many small FGSM steps."""
        x = tf.convert_to_tensor(x, dtype=tf.float32)
        x_adv = x
        for _ in range(iterations):
            x_adv = x_adv + alpha * tf.sign(self.get_gradient(x_adv, y))
            x_adv = self._project(x_adv, x, epsilon)
        return x_adv.numpy()

    def mim(self, x, y, epsilon=cfg.ATTACK_EPSILON, alpha=cfg.ATTACK_ALPHA,
            iterations=cfg.ATTACK_ITERATIONS, decay=1.0):
        """Momentum Iterative Method: PGD steps along an accumulated gradient."""
        x = tf.convert_to_tensor(x, dtype=tf.float32)
        x_adv = x
        momentum = tf.zeros_like(x)
        for _ in range(iterations):
            grad = self.get_gradient(x_adv, y)
            scale = tf.reduce_mean(tf.abs(grad), axis=[1, 2], keepdims=True) + 1e-10
            momentum = decay * momentum + grad / scale
            x_adv = self._project(x_adv + alpha * tf.sign(momentum), x, epsilon)
        return x_adv.numpy()

    def uap(self, x, y, epsilon=cfg.ATTACK_EPSILON, iterations=cfg.UAP_ITERATIONS):
        """Universal Adversarial Perturbation: one noise pattern for every window."""
        x = tf.convert_to_tensor(x, dtype=tf.float32)
        v = tf.zeros_like(x[0:1])
        for _ in range(iterations):
            i = np.random.randint(0, len(x))
            perturbed = tf.clip_by_value(x[i:i + 1] + v, 0.0, 1.0)
            grad = self.get_gradient(perturbed, y[i:i + 1])
            v = tf.clip_by_value(v + 0.005 * tf.sign(grad), -epsilon, epsilon)
        return tf.clip_by_value(x + v, 0.0, 1.0).numpy()

    def bandlimited_pgd(self, x, y, epsilon=cfg.ATTACK_EPSILON,
                        iterations=cfg.ATTACK_ITERATIONS,
                        cutoff=cfg.BANDLIMITED_CUTOFF, fs=cfg.SAMPLING_RATE):
        """PGD noise passed through a low-pass filter, like smooth interference."""
        x = np.asarray(x, dtype=np.float32)
        noise = self.pgd(x, y, epsilon=epsilon, iterations=iterations) - x
        b, a = butter(4, cutoff / (0.5 * fs), btype="low", analog=False)
        return np.clip(x + filtfilt(b, a, noise, axis=1), 0.0, 1.0)

    @staticmethod
    def replay(x, shift_fraction=cfg.REPLAY_SHIFT):
        """Shift each window in time."""
        x = np.asarray(x)
        return np.roll(x, int(x.shape[1] * shift_fraction), axis=1)

    def run_all(self, x, y):
        """Yield (name, attacked windows) for all six attacks, default settings."""
        yield "FGSM", self.fgsm(x, y)
        yield "PGD", self.pgd(x, y)
        yield "MIM", self.mim(x, y)
        yield "UAP", self.uap(x, y)
        yield "Bandlimited", self.bandlimited_pgd(x, y)
        yield "Replay", self.replay(x)
