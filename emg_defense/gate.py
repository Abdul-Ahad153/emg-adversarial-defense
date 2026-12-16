"""CCRM confidence gate: block a movement when the model is not confident."""
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from . import config as cfg


class ConfidenceRejectGate:
    def __init__(self, model, threshold=None):
        self.model = model
        self.threshold = threshold

    def calibrate(self, x_val, y_val, max_clean_rejection=cfg.MAX_CLEAN_REJECTION):
        """Pick the highest threshold that blocks at most 5% of clean windows.

        The search stops at 0.50, so a low-confidence model can end up above
        the rejection limit.
        """
        probs = self.model.predict(x_val, verbose=0)
        confidence, predictions = probs.max(axis=1), probs.argmax(axis=1)
        self.threshold = 0.50
        for t in np.linspace(0.9999, 0.50, 1000):
            accepted = confidence >= t
            if np.mean(~accepted) <= max_clean_rejection:
                self.threshold = float(t)
                if accepted.any():
                    acc = accuracy_score(y_val[accepted], predictions[accepted])
                    print(f"Validation accuracy on accepted windows: {acc:.2%}")
                break
        print(f"Gate threshold: {self.threshold:.4f}")
        return self.threshold

    def evaluate(self, x, y_true, name=""):
        """Return and print how the gate handles a set of windows."""
        if self.threshold is None:
            raise RuntimeError("Call calibrate() before evaluate().")
        probs = self.model.predict(x, verbose=0)
        predictions = probs.argmax(axis=1)
        accepted = probs.max(axis=1) >= self.threshold
        correct = predictions == y_true

        result = {
            "blocked": float(np.mean(~accepted)),
            "accepted_accuracy": 0.0,
            "accepted_f1": 0.0,
            "correct_actuation": float(np.mean(accepted & correct)),
            "wrong_actuation": float(np.mean(accepted & ~correct)),
        }
        if accepted.any():
            result["accepted_accuracy"] = accuracy_score(y_true[accepted], predictions[accepted])
            result["accepted_f1"] = f1_score(y_true[accepted], predictions[accepted],
                                             average="macro", zero_division=0)
        print(f"{name:<28} blocked {result['blocked']:7.2%} | "
              f"accuracy of accepted {result['accepted_accuracy']:7.2%} | "
              f"wrong movements {result['wrong_actuation']:6.2%}")
        return result
