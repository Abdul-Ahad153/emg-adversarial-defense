"""How results change with attack strength.

1. PGD against the robust model and gate, over epsilon and iterations.
2. FGSM and PGD against both models with the settings from Cha et al., no gate.
"""
from _common import accuracy, make_parser, one_hot, prepare

from emg_defense import config as cfg
from emg_defense import visualization as viz
from emg_defense.attacks import EMGAttacker
from emg_defense.gate import ConfidenceRejectGate
from emg_defense.models import load_trained_model

PGD_EPSILONS = (0.01, 0.02, 0.03, 0.06, 0.07)
PGD_ITERATIONS = (10, 15, 20, 30, 50)
CHA_SETTINGS = ((0.001, 0.0005), (0.002, 0.001), (0.005, 0.0025), (0.01, 0.005))  # epsilon, alpha


def main():
    parser = make_parser(__doc__)
    parser.add_argument("--model", help="Local robust .keras file (default: Hugging Face)")
    parser.add_argument("--base-model", help="Local base .keras file (default: Hugging Face)")
    args = parser.parse_args()
    data = prepare(args)
    models = {"Base model": load_trained_model(args.base_model, cfg.HF_BASE_MODEL),
              "Robust model": load_trained_model(args.model, cfg.HF_ROBUST_MODEL)}
    X, y, y_cat = data.X_test, data.y_test, one_hot(data.y_test)

    robust = models["Robust model"]
    gate = ConfidenceRejectGate(robust)
    gate.calibrate(data.X_val, data.y_val)
    attacker = EMGAttacker(robust)
    print("\nPGD strength sweep against the robust model and gate")
    for iterations in PGD_ITERATIONS:
        for epsilon in PGD_EPSILONS:
            x_adv = attacker.pgd(X, y_cat, epsilon=epsilon, iterations=iterations)
            gate.evaluate(x_adv, y, f"PGD iter={iterations} eps={epsilon}")

    print("\nCha et al. settings, no gate")
    labels = ["Clean"] + [f"eps={eps}" for eps, _ in CHA_SETTINGS]
    for attack in ("fgsm", "pgd"):
        series = {}
        for name, model in models.items():
            attacker = EMGAttacker(model)
            scores = [accuracy(model, X, y)]
            for epsilon, alpha in CHA_SETTINGS:
                step = {"alpha": alpha} if attack == "pgd" else {}
                scores.append(accuracy(model, getattr(attacker, attack)(X, y_cat, epsilon=epsilon, **step), y))
            series[name] = scores
            print(f"{attack.upper():<5} {name:<13}", " ".join(f"{s:7.2%}" for s in scores))
        viz.plot_grouped_bars(labels, series, f"{attack.upper()} sweep without the gate",
                              args.output_dir / f"sweep_{attack}.png")


if __name__ == "__main__":
    main()
