"""Fast checks on synthetic data. NinaPro DB5 is not needed."""
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.io as sio
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from emg_defense import config as cfg
from emg_defense import models
from emg_defense.attacks import ATTACK_NAMES, EMGAttacker
from emg_defense.data import load_subject, split_dataset
from emg_defense.gate import ConfidenceRejectGate


@pytest.fixture(scope="module")
def batch():
    rng = np.random.default_rng(0)
    x = rng.random((8, cfg.WINDOW_SIZE, cfg.NUM_CHANNELS), dtype=np.float32)
    y = rng.integers(0, cfg.NUM_CLASSES, 8)
    return x, tf.keras.utils.to_categorical(y, cfg.NUM_CLASSES)


@pytest.fixture(scope="module")
def model():
    tf.keras.utils.set_random_seed(0)
    return models.build_eca_transformer()


def test_load_subject_labels_and_range(tmp_path):
    rng = np.random.default_rng(0)
    (tmp_path / "s1").mkdir()
    for exercise, gestures in (("E1", 12), ("E2", 17), ("E3", 23)):
        stimulus = np.concatenate([np.r_[np.zeros(60), np.full(400, g)] for g in range(1, gestures + 1)])
        sio.savemat(tmp_path / "s1" / f"S1_{exercise}_A1.mat", {
            "emg": rng.normal(size=(len(stimulus), cfg.NUM_CHANNELS)),
            "stimulus": stimulus.astype(int).reshape(-1, 1)})
    X, y = load_subject(tmp_path)
    assert X.shape[1:] == (cfg.WINDOW_SIZE, cfg.NUM_CHANNELS)
    assert X.min() >= 0 and X.max() <= 1
    assert set(y) == set(range(cfg.NUM_CLASSES))

    data = split_dataset(X, y)
    assert len(data.X_train) + len(data.X_val) + len(data.X_test) == len(X)


@pytest.mark.parametrize("build", [models.build_eca_transformer, models.build_cnn_baseline,
                                   models.build_tcn_baseline])
def test_models_output_probabilities(build, batch):
    probs = build()(batch[0]).numpy()
    assert probs.shape == (8, cfg.NUM_CLASSES)
    np.testing.assert_allclose(probs.sum(axis=1), 1, atol=1e-5)


def test_attacks_respect_bounds(model, batch):
    x, y = batch
    results = dict(EMGAttacker(model).run_all(x, y))
    assert tuple(results) == ATTACK_NAMES
    for name, x_adv in results.items():
        assert x_adv.shape == x.shape
        assert x_adv.min() >= 0 and x_adv.max() <= 1
        if name in ("FGSM", "PGD", "MIM", "UAP"):
            assert np.abs(x_adv - x).max() <= cfg.ATTACK_EPSILON + 1e-6


def test_gate_fractions_add_up(model, batch):
    x, y = batch
    result = ConfidenceRejectGate(model, threshold=0.02).evaluate(x, y.argmax(axis=1))
    total = result["blocked"] + result["correct_actuation"] + result["wrong_actuation"]
    assert total == pytest.approx(1)
