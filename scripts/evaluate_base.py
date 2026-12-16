"""Phase 1 and 2: clean accuracy of the undefended model, then six attacks on it."""
from _common import accuracy, make_parser, one_hot, prepare

import numpy as np
from sklearn.metrics import classification_report

from emg_defense import config as cfg
from emg_defense import visualization as viz
from emg_defense.attacks import EMGAttacker
from emg_defense.models import load_trained_model


def main():
    parser = make_parser(__doc__)
    parser.add_argument("--model", help="Local .keras file (default: download from Hugging Face)")
    args = parser.parse_args()
    data = prepare(args)
    model = load_trained_model(args.model, cfg.HF_BASE_MODEL)
    X, y, out = data.X_test, data.y_test, args.output_dir

    predictions = model.predict(X, verbose=0).argmax(axis=1)
    scores = {"Clean": float((predictions == y).mean())}
    print(f"\nClean test accuracy: {scores['Clean']:.2%}\n")
    print(classification_report(y, predictions, zero_division=0))
    viz.plot_confusion_matrix(y, predictions, "Base model confusion matrix",
                              out / "base_confusion_matrix.png")

    for name, x_adv in EMGAttacker(model).run_all(X, one_hot(y)):
        scores[name] = accuracy(model, x_adv, y)
        print(f"{name:<12} accuracy {scores[name]:7.2%} | mean noise {np.abs(x_adv - X).mean():.5f}")
        viz.plot_probabilities(model, X[:1], x_adv[:1], y[0], f"Base model: {name}",
                               out / f"base_probabilities_{name}.png")
        viz.plot_confidence_scatter(model, X, x_adv, y, f"Base model: {name}",
                                    out / f"base_scatter_{name}.png")

    viz.plot_grouped_bars(list(scores), {"Base model": list(scores.values())},
                          f"Vulnerability of the base model (epsilon = {cfg.ATTACK_EPSILON})",
                          out / "base_vulnerability.png")


if __name__ == "__main__":
    main()
