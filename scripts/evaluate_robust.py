"""Evaluate the robust model, with and without the confidence gate."""
from _common import accuracy, make_parser, one_hot, prepare

from emg_defense import config as cfg
from emg_defense import visualization as viz
from emg_defense.attacks import EMGAttacker
from emg_defense.gate import ConfidenceRejectGate
from emg_defense.models import load_trained_model


def main():
    parser = make_parser(__doc__)
    parser.add_argument("--model", help="Local robust .keras file (default: Hugging Face)")
    parser.add_argument("--base-model", help="Local base .keras file (default: Hugging Face)")
    args = parser.parse_args()
    data = prepare(args)
    robust = load_trained_model(args.model, cfg.HF_ROBUST_MODEL)
    base = load_trained_model(args.base_model, cfg.HF_BASE_MODEL)
    X, y, out = data.X_test, data.y_test, args.output_dir

    predictions = robust.predict(X, verbose=0).argmax(axis=1)
    viz.plot_confusion_matrix(y, predictions, "Robust model confusion matrix",
                              out / "robust_confusion_matrix.png")

    gate = ConfidenceRejectGate(robust)
    gate.calibrate(data.X_val, data.y_val)

    print("\nRobust model with the gate")
    gated = {"Clean": gate.evaluate(X, y, "Clean")}
    raw = {"Clean": accuracy(robust, X, y)}
    for name, x_adv in EMGAttacker(robust).run_all(X, one_hot(y)):
        gated[name] = gate.evaluate(x_adv, y, name)
        raw[name] = accuracy(robust, x_adv, y)
        viz.plot_confidence_scatter(robust, X, x_adv, y, f"Robust model with gate: {name}",
                                    out / f"robust_scatter_{name}.png", gate.threshold)
    viz.plot_gate_summary(gated, out / "robust_gate_summary.png")

    # Each model is attacked with gradients from itself
    base_raw = {"Clean": accuracy(base, X, y)}
    for name, x_adv in EMGAttacker(base).run_all(X, one_hot(y)):
        base_raw[name] = accuracy(base, x_adv, y)

    print("\nAccuracy without the gate")
    for name in raw:
        print(f"{name:<12} base {base_raw[name]:7.2%} | robust {raw[name]:7.2%}")
    viz.plot_grouped_bars(list(raw), {"Base model": list(base_raw.values()),
                                      "Robust model (no gate)": list(raw.values())},
                          "Base and robust model without the gate",
                          out / "base_vs_robust_no_gate.png")


if __name__ == "__main__":
    main()
