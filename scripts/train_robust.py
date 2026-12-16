"""Train the ECA-Transformer with mixed adversarial training."""
from _common import accuracy, make_parser, prepare

from emg_defense import config as cfg
from emg_defense.adversarial_training import train_robust
from emg_defense.models import build_eca_transformer


def main():
    parser = make_parser(__doc__)
    parser.add_argument("--epochs", type=int, default=cfg.EPOCHS)
    args = parser.parse_args()
    data = prepare(args)

    model = build_eca_transformer()
    train_robust(model, data, steps=7, use_ema=True, epochs=args.epochs)
    print(f"Clean test accuracy: {accuracy(model, data.X_test, data.y_test):.2%}")
    path = args.output_dir / "robust_model.keras"
    model.save(path)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
