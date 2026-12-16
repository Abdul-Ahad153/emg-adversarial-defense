"""Figures used in the evaluation scripts. Each function saves one PNG."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def plot_confusion_matrix(y_true, y_pred, title, path):
    fig, ax = plt.subplots(figsize=(26, 22))
    sns.heatmap(confusion_matrix(y_true, y_pred, normalize="true"), cmap="coolwarm",
                linewidths=0.4, linecolor="gray", ax=ax)
    ax.set(title=title, xlabel="Predicted", ylabel="True")
    _save(fig, path)


def plot_probabilities(model, clean, attacked, true_label, title, path, threshold=None):
    """Confidence before and after an attack, for classes above 1%."""
    before = model.predict(clean, verbose=0)[0]
    after = model.predict(attacked, verbose=0)[0]
    shown = set(np.where((before > 0.01) | (after > 0.01))[0])
    shown = sorted(shown | {int(true_label), int(before.argmax()), int(after.argmax())})

    x = np.arange(len(shown))
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - 0.175, before[shown], 0.35, label="Before attack", color="green", alpha=0.7)
    ax.bar(x + 0.175, after[shown], 0.35, label="After attack", color="firebrick", alpha=0.8)
    if threshold is not None:
        ax.axhline(threshold, color="red", linestyle="--", linewidth=2,
                   label=f"Gate threshold ({threshold:.2f})")
    ax.set_title(f"{title}\nTrue label: class {true_label} | After attack: class {after.argmax()}",
                 fontsize=11)
    ax.set_ylabel("Model confidence")
    ax.set_xticks(x, [f"Class {i}" for i in shown], rotation=45, ha="right")
    ax.set_ylim(0, 1.1)
    ax.grid(axis="y", linestyle=":", alpha=0.7)
    ax.legend(fontsize=9)
    _save(fig, path)


def plot_confidence_scatter(model, clean, attacked, y_true, title, path, threshold=None,
                            num_samples=200):
    """Confidence of clean and attacked windows, coloured by correctness."""
    clean_conf = model.predict(clean[:num_samples], verbose=0).max(axis=1)
    probs = model.predict(attacked[:num_samples], verbose=0)
    conf, correct = probs.max(axis=1), probs.argmax(axis=1) == y_true[:num_samples]
    index = np.arange(len(conf))

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.scatter(index, clean_conf, color="green", alpha=0.4, s=30, label="Clean")
    ax.scatter(index[correct], conf[correct], color="blue", alpha=0.9, marker="*", s=60,
               label="Attacked (correct)")
    ax.scatter(index[~correct], conf[~correct], color="firebrick", alpha=0.9, marker="X", s=40,
               label="Attacked (wrong)")
    if threshold is not None:
        ax.axhline(threshold, color="red", linewidth=2, label=f"Gate threshold ({threshold:.2f})")
        ax.axhspan(0, threshold, color="red", alpha=0.08, label="Blocked")
        ax.axhspan(threshold, 1.05, color="green", alpha=0.08, label="Allowed")
    ax.set(title=title, xlabel="Sample", ylabel="Maximum confidence", ylim=(0, 1.05))
    ax.legend(loc="lower right", fontsize=9)
    _save(fig, path)


def plot_grouped_bars(labels, series, title, path):
    """Accuracy bars. `series` maps a legend label to fractions, one per x label."""
    x = np.arange(len(labels))
    width = 0.7 / len(series)
    colors = ["firebrick", "royalblue", "seagreen"]
    fig, ax = plt.subplots(figsize=(12, 6))
    for i, (name, values) in enumerate(series.items()):
        offset = (i - (len(series) - 1) / 2) * width
        bars = ax.bar(x + offset, np.array(values) * 100, width, label=name,
                      color=colors[i % len(colors)], alpha=0.85)
        ax.bar_label(bars, fmt="%.1f%%", fontsize=9, fontweight="bold", padding=2)
    ax.set(title=title, ylabel="Accuracy (%)", ylim=(0, 110))
    ax.set_xticks(x, labels)
    ax.legend(fontsize=10)
    _save(fig, path)


def plot_gate_summary(results, path):
    """Stacked bars: correct, wrong and blocked movements for each attack."""
    names = list(results)
    parts = [("correct_actuation", "Correct movement", "#4CAF50"),
             ("wrong_actuation", "Wrong movement", "#F44336"),
             ("blocked", "Blocked by the gate", "#9E9E9E")]
    bottom = np.zeros(len(names))
    fig, ax = plt.subplots(figsize=(12, 7))
    for key, label, color in parts:
        values = np.array([results[n][key] for n in names]) * 100
        ax.bar(names, values, bottom=bottom, color=color, edgecolor="white", label=label)
        for i, v in enumerate(values):
            if v > (0.5 if key == "wrong_actuation" else 5):
                ax.text(i, bottom[i] + v / 2, f"{v:.1f}%", ha="center", va="center",
                        fontweight="bold", color="black" if key == "wrong_actuation" else "white")
        bottom += values
    ax.set(title="Robust model with the confidence gate", ylabel="Share of test windows (%)",
           ylim=(0, 105))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3)
    _save(fig, path)
