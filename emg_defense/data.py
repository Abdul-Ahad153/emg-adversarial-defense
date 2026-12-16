"""NinaPro DB5 loading, preprocessing and splitting."""
import glob
import os
from typing import NamedTuple

import numpy as np
import scipy.io as sio
from scipy.signal import butter, filtfilt
from sklearn.model_selection import train_test_split

from . import config as cfg

# Each exercise file numbers its gestures from 1, so labels are shifted
# to give every gesture a unique id across the three exercises.
EXERCISE_OFFSETS = {"E1": 0, "E2": 12, "E3": 29}


class Dataset(NamedTuple):
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray


def butter_lowpass_filter(data, cutoff=cfg.CUTOFF_FREQ, fs=cfg.SAMPLING_RATE, order=4):
    """Zero-phase Butterworth low-pass filter that extracts the EMG envelope."""
    b, a = butter(order, cutoff / (0.5 * fs), btype="low", analog=False)
    return filtfilt(b, a, data, axis=0)


def _exercise_offset(filename):
    for exercise, offset in EXERCISE_OFFSETS.items():
        if exercise in filename:
            return offset
    return None


def load_subject(root_path, subject_id="s1"):
    """Load one subject and return (windows, labels).

    Steps: rectify, low-pass filter, min-max normalise each channel over all
    of the subject's recordings, cut into windows, label each window by
    majority vote, and drop windows where the hand is at rest.
    """
    subject_path = os.path.join(root_path, subject_id)
    if not os.path.isdir(subject_path):
        raise FileNotFoundError(f"Subject folder not found: {subject_path}")

    recordings = []
    # The original notebooks used glob order, which can differ between machines.
    # Sorting makes the split repeatable.
    for path in sorted(glob.glob(os.path.join(subject_path, "*.mat"))):
        offset = _exercise_offset(os.path.basename(path))
        if offset is None:
            continue
        mat = sio.loadmat(path)
        if "emg" not in mat or "stimulus" not in mat:
            continue
        envelope = butter_lowpass_filter(np.abs(mat["emg"]))
        recordings.append((envelope, mat["stimulus"], offset))

    if not recordings:
        raise ValueError(f"No usable .mat recordings in {subject_path}")

    envelopes = np.concatenate([r[0] for r in recordings], axis=0)
    channel_min = envelopes.min(axis=0)
    channel_range = np.clip(envelopes.max(axis=0) - channel_min, 1e-8, None)

    windows, labels = [], []
    for envelope, stimulus, offset in recordings:
        normalized = (envelope - channel_min) / channel_range
        for start in range(0, len(normalized) - cfg.WINDOW_SIZE, cfg.STEP_SIZE):
            end = start + cfg.WINDOW_SIZE
            label = np.argmax(np.bincount(stimulus[start:end].flatten()))
            if label != 0:   # 0 is rest
                windows.append(normalized[start:end])
                labels.append(label + offset)

    X = np.array(windows, dtype=np.float32)
    y = np.array(labels, dtype=np.int32) - 1   # 0-based labels
    return X, y


def split_dataset(X, y):
    """Stratified 70/15/15 train, validation and test split."""
    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y, test_size=0.30, random_state=cfg.SEED, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(
        X_rest, y_rest, test_size=0.50, random_state=cfg.SEED, stratify=y_rest)
    return Dataset(X_train, y_train, X_val, y_val, X_test, y_test)


def load_dataset(root_path, subject_id="s1"):
    return split_dataset(*load_subject(root_path, subject_id))
