"""Shared setup for the command-line scripts."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import tensorflow as tf  # noqa: E402

from emg_defense import config as cfg  # noqa: E402
from emg_defense.data import load_dataset  # noqa: E402


def make_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data-dir", required=True,
                        help="NinaPro DB5 folder that contains s1/, s2/, ...")
    parser.add_argument("--subject", default="s1")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    return parser


def prepare(args):
    """Fix the random seed, create the output folder and load the data."""
    tf.keras.utils.set_random_seed(cfg.SEED)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data = load_dataset(args.data_dir, args.subject)
    print(f"Windows: train {len(data.X_train)}, val {len(data.X_val)}, test {len(data.X_test)}")
    return data


def one_hot(y):
    return tf.keras.utils.to_categorical(y, cfg.NUM_CLASSES)


def accuracy(model, x, y):
    return float((model.predict(x, verbose=0).argmax(axis=1) == y).mean())
