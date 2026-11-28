from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix


def plot_confusion_matrix(y_true,y_pred,class_names: list[str],title: str,save_path: Path | None = None,show: bool = True,):

    # Import here so training does not require a display backend unless used.
    import matplotlib

    if not show:
        matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    labels = list(range(len(class_names)))
    counts = confusion_matrix(y_true, y_pred, labels=labels)

    row_totals = counts.sum(axis=1, keepdims=True)
    normalized = np.divide(
        counts,
        row_totals,
        out=np.zeros_like(counts, dtype=float),
        where=row_totals > 0,
    )

    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    image = ax.imshow(normalized, cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Fraction of true class")

    ax.set_xticks(labels, labels=class_names, rotation=35, ha="right")
    ax.set_yticks(labels, labels=class_names)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(title)

    for i in labels:
        for j in labels:
            value = normalized[i, j]
            ax.text(
                j,
                i,
                f"{counts[i, j]}\n({value:.2f})",
                ha="center",
                va="center",
                fontsize=9,
                color="white" if value > 0.5 else "black",
            )

    fig.tight_layout()

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")

    if show:
        plt.show()

    plt.close(fig)

    return counts


def _pyplot(show: bool):
    import matplotlib

    if not show:
        matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    return plt


def _finish(fig, plt, save_path, show):
    fig.tight_layout()
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def plot_tradeoff_curves(curves: dict, chosen: dict, title: str, save_path=None, show: bool = True, max_frr: float | None = None):

    plt = _pyplot(show)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    colors = {
        "confidence": "tab:orange", "entropy": "tab:orange",
        "distance": "tab:blue", "benign_distance": "tab:blue",
        "combined": "tab:green", "anomaly": "tab:purple",
        "uncertainty_only": "tab:orange", "distance_only": "tab:blue",
        "benign_distance_only": "tab:blue",
        "uncertainty_and_distance": "tab:green",
        "uncertainty_and_benign_distance": "tab:green",
    }

    for method, points in curves.items():
        ax.plot(points[:, 0], points[:, 1], label=method, color=colors.get(method), linewidth=1.8)
        if method in chosen:
            ax.scatter(*chosen[method], color=colors.get(method), edgecolor="black", zorder=5, s=60)

    if max_frr is not None:
        ax.axvline(max_frr, color="gray", linestyle="--", linewidth=1, label=f"budget {max_frr:.0%}")

    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Known-class false rejection rate (validation)")
    ax.set_ylabel("Pseudo-unknown (DoS) rejection rate")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    _finish(fig, plt, save_path, show)


def plot_score_histograms(
    known: dict,
    unknown: dict,
    thresholds: dict,
    title: str,
    save_path=None,
    show: bool = True,
    uncertainty: str = "confidence",
    mode: str = "unknown",
):
    """Plot the selected uncertainty and geometric scores for validation data.

    Accepts current threshold names as well as the historical tau_c/tau_h/tau_d/tau_b keys.
    """
    if uncertainty not in ("confidence", "entropy"):
        raise ValueError("uncertainty must be 'confidence' or 'entropy'.")
    if mode not in ("unknown", "anomaly"):
        raise ValueError("mode must be 'unknown' or 'anomaly'.")

    plt = _pyplot(show)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    uncertainty_key = "confidence" if uncertainty == "confidence" else "entropy"
    if uncertainty_key == "confidence" and uncertainty_key not in known:
        uncertainty_key = "conf"
    uncertainty_threshold = thresholds.get(
        "confidence_threshold" if uncertainty == "confidence" else "normalized_entropy_threshold",
        thresholds.get("tau_c" if uncertainty == "confidence" else "tau_h"),
    )
    distance_key = "dist_pred" if mode == "unknown" else "dist_benign"
    distance_threshold = thresholds.get(
        "distance_threshold",
        thresholds.get("tau_d" if mode == "unknown" else "tau_b"),
    )
    distance_label = (
        "Normalized distance to predicted-class centroid"
        if mode == "unknown" else "Normalized distance to Benign centroid"
    )
    panels = [
        (
            uncertainty_key,
            "Maximum predicted probability" if uncertainty == "confidence" else "Normalized Shannon entropy",
            uncertainty_threshold,
            np.linspace(0.0, 1.0, 51),
        ),
        (distance_key, distance_label, distance_threshold, None),
    ]

    for ax, (key, label, threshold, bins) in zip(axes, panels):
        known_values = np.asarray(known[key], dtype=float)
        unknown_values = np.asarray(unknown[key], dtype=float)
        if bins is None:
            visible_max = float(np.quantile(np.concatenate([known_values, unknown_values]), 0.99))
            if not np.isfinite(visible_max) or visible_max <= 0.0:
                visible_max = 1.0
            bins = np.linspace(0.0, visible_max, 51)

        ax.hist(np.clip(known_values, bins[0], bins[-1]), bins=bins, alpha=0.6, density=True,
                label="known classes", color="tab:blue")
        ax.hist(np.clip(unknown_values, bins[0], bins[-1]), bins=bins, alpha=0.6, density=True,
                label="DoS (pseudo-unknown)", color="tab:red")
        if threshold is not None and np.isfinite(threshold):
            if bins[0] <= threshold <= bins[-1]:
                ax.axvline(threshold, color="black", linestyle="--", linewidth=1.2,
                           label=f"threshold {threshold:.3f}")
            else:
                ax.plot([], [], color="black", linestyle="--", linewidth=1.2,
                        label=f"threshold {threshold:.3f} (outside view)")
        ax.set_xlim(float(bins[0]), float(bins[-1]))
        ax.set_xlabel(label)
        ax.set_ylabel("Density")
        ax.legend()

    fig.suptitle(title)
    _finish(fig, plt, save_path, show)


def plot_anomaly_histograms(groups: dict, thresholds: dict, title: str, save_path=None, show: bool = True):
    """Entropy and distance-to-Benign per group, e.g. {"Benign": scores, "known attacks": scores, "DoS": scores}."""
    plt = _pyplot(show)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    colors = ["tab:blue", "tab:green", "tab:red", "tab:gray"]

    all_dist = np.concatenate([g["dist_benign"] for g in groups.values()])
    panels = [
        ("entropy", "Normalized entropy (0 = certain, 1 = uniform)", thresholds.get("tau_h"), np.linspace(0, 1, 51)),
        ("dist_benign", "Distance to Benign centroid (Benign radii)", thresholds.get("tau_b"), np.linspace(0, np.quantile(all_dist, 0.99), 51)),
    ]

    for ax, (key, label, tau, bins) in zip(axes, panels):
        for color, (name, scores) in zip(colors, groups.items()):
            ax.hist(np.clip(scores[key], bins[0], bins[-1]), bins=bins, alpha=0.5, density=True, label=name, color=color)
        if tau is not None and np.isfinite(tau):
            ax.axvline(tau, color="black", linestyle="--", linewidth=1.2, label=f"threshold {tau:.3f}")
        ax.set_xlabel(label)
        ax.set_ylabel("Density")
        ax.legend()

    fig.suptitle(title)
    _finish(fig, plt, save_path, show)


def plot_outcome_table(table, title: str, save_path=None, show: bool = True):

    plt = _pyplot(show)

    counts = table.to_numpy()
    totals = counts.sum(axis=1, keepdims=True)
    fractions = np.divide(counts, totals, out=np.zeros_like(counts, dtype=float), where=totals > 0)

    fig, ax = plt.subplots(figsize=(1.3 * counts.shape[1] + 2.5, 0.75 * counts.shape[0] + 2))
    image = ax.imshow(fractions, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Fraction of true class")

    ax.set_xticks(range(counts.shape[1]), labels=table.columns, rotation=35, ha="right")
    ax.set_yticks(range(counts.shape[0]), labels=table.index)
    ax.set_xlabel("Output")
    ax.set_ylabel("True class")
    ax.set_title(title)

    for i in range(counts.shape[0]):
        for j in range(counts.shape[1]):
            ax.text(j, i, f"{counts[i, j]}\n({fractions[i, j]:.2f})", ha="center", va="center", fontsize=8,
                    color="white" if fractions[i, j] > 0.5 else "black")

    _finish(fig, plt, save_path, show)
