"""Train the 1D-CNN and TCN baselines, then evaluate them behind the gate."""
from _common import make_parser, one_hot, prepare

from emg_defense import config as cfg
from emg_defense.adversarial_training import train_robust
from emg_defense.attacks import EMGAttacker
from emg_defense.gate import ConfidenceRejectGate
from emg_defense.models import build_cnn_baseline, build_tcn_baseline

BASELINES = {"cnn": build_cnn_baseline, "tcn": build_tcn_baseline}


def main():
    parser = make_parser(__doc__)
    parser.add_argument("--models", nargs="+", choices=BASELINES, default=list(BASELINES))
    parser.add_argument("--epochs", type=int, default=cfg.EPOCHS)
    args = parser.parse_args()
    data = prepare(args)

    for name in args.models:
        print(f"\n=== {name.upper()} baseline ===")
        model = BASELINES[name]()
        train_robust(model, data, steps=10, epochs=args.epochs)
        model.save(args.output_dir / f"{name}_baseline.keras")

        gate = ConfidenceRejectGate(model)
        gate.calibrate(data.X_val, data.y_val)
        gate.evaluate(data.X_test, data.y_test, "Clean")
        for attack, x_adv in EMGAttacker(model).run_all(data.X_test, one_hot(data.y_test)):
            gate.evaluate(x_adv, data.y_test, attack)


if __name__ == "__main__":
    main()
