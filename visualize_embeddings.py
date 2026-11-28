import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from utilis.experiment import PSEUDO_UNKNOWN_CLASS, compute_outputs, encode_known, load_experiment, load_split

# One fixed color per class across every configuration and figure.
CLASS_COLORS = {
    "Benign": "#4C72B0",
    "Generic": "#DD8452",
    "Exploits": "#55A868",
    "Fuzzers": "#C44E52",
    "Reconnaissance": "#8172B3",
    "Backdoor": "#937860",
    "Shellcode": "#DA8BC3",
    "DoS": "#222222",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Project train, validation, or final-test embeddings to 2-D with PCA and/or UMAP.")
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--checkpoint", choices=["best", "last"], default="best")
    parser.add_argument("--split", choices=["validation", "test"], default="validation",
                        help="Evaluation split to plot beside training data (default: validation).")
    parser.add_argument("--final", action="store_true", help="Required when plotting the test split.")
    parser.add_argument("--method", choices=["pca", "umap", "both"], default="both")
    parser.add_argument("--max-per-class", type=int, default=2000,
                        help="Random points per class to fit and plot; use 0 to include every row (default: 2000).")
    parser.add_argument("--n-neighbors", type=int, default=30, help="UMAP n_neighbors (default: 30).")
    parser.add_argument("--min-dist", type=float, default=0.1, help="UMAP min_dist (default: 0.1).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    if args.split == "test" and not args.final:
        parser.error("--split test requires --final after the evaluation protocol has been frozen.")
    if args.max_per_class < 0:
        parser.error("--max-per-class must be non-negative.")
    return args


def sample_per_class(labels, max_per_class, rng):
    keep = []
    for name in sorted(set(labels)):
        idx = np.flatnonzero(labels == name)
        if max_per_class > 0 and len(idx) > max_per_class:
            idx = rng.choice(idx, max_per_class, replace=False)
        keep.append(idx)
    return np.sort(np.concatenate(keep))


def compactness(embeddings, labels, class_names):
    
    centroids = {c: embeddings[labels == c].mean(axis=0) for c in class_names}
    rows = {}
    for c in class_names:
        points = embeddings[labels == c]
        spread = float(np.linalg.norm(points - centroids[c], axis=1).mean())
        nearest_name, separation = min(
            ((o, float(np.linalg.norm(centroids[c] - centroids[o]))) for o in class_names if o != c),
            key=lambda item: item[1],
        )
        rows[c] = {"spread": spread, "separation": separation, "nearest_class": nearest_name, "ratio": spread / separation}
    return rows, centroids


def plot_projection(train_2d, train_labels, eval_2d, eval_labels, centroids_2d, class_names,
                    title, save_path, show, eval_split):
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.2), sharex=True, sharey=True)
    eval_categories = sorted(set(eval_labels) - set(class_names))
    palette = plt.get_cmap("tab20")
    category_colors = dict(CLASS_COLORS)
    for index, name in enumerate(eval_categories):
        if name not in category_colors:
            category_colors[name] = palette(index % 20)
    eval_title = (
        "Validation embeddings (known + DoS pseudo-unknown)"
        if eval_split == "validation"
        else "Test embeddings (true labels, including held-out unknown categories)"
    )
    panels = [
        (axes[0], train_2d, train_labels, "Training embeddings (real rows, known classes)"),
        (axes[1], eval_2d, eval_labels, eval_title),
    ]

    for ax, points, labels, subtitle in panels:
        order = class_names if ax is axes[0] else class_names + eval_categories
        for name in order:
            mask = labels == name
            if not mask.any():
                continue
            is_unknown = name not in class_names
            if name == PSEUDO_UNKNOWN_CLASS:
                display_name = f"{name} (pseudo-unknown)"
            elif is_unknown:
                display_name = f"{name} (held-out unknown)" if eval_split == "test" else f"{name} (unseen)"
            else:
                display_name = name
            ax.scatter(
                points[mask, 0], points[mask, 1],
                s=10 if is_unknown else 4,
                marker="x" if is_unknown else "o",
                alpha=0.6 if is_unknown else 0.35,
                linewidths=0.6 if is_unknown else 0,
                color=category_colors.get(name, "gray"),
                label=display_name,
                rasterized=True,
            )
        for name in class_names:
            ax.scatter(*centroids_2d[name], marker="*", s=260, color=category_colors.get(name, "gray"), edgecolor="black", linewidth=1.2, zorder=5)
        ax.set_title(subtitle)
        ax.set_xticks([])
        ax.set_yticks([])

    handles, labels = axes[1].get_legend_handles_labels()
    legend = fig.legend(handles, labels, loc="lower center", ncol=len(labels), markerscale=3, frameon=False)
    for handle in legend.legend_handles:
        handle.set_alpha(1)
    fig.suptitle(title + "\nStars = known-class centroids from training embeddings; unknowns retain their true category")
    fig.tight_layout(rect=(0, 0.08, 1, 0.96))

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    experiment = load_experiment(args.experiment, args.checkpoint)
    class_names = experiment["class_names"]
    tag = f"Config {experiment['dataset']} | {experiment['feature_set']} | loss: {experiment['loss_type']}"

    X_train, y_train = load_split(experiment, "train", real_rows_only=True)
    X_val, y_val = load_split(experiment, "validation")
    X_eval, y_eval = (X_val, y_val) if args.split == "validation" else load_split(experiment, "test")
    y_train = np.asarray(y_train, dtype=object)
    y_val = np.asarray(y_val, dtype=object)
    y_eval = np.asarray(y_eval, dtype=object)

    _, train_emb = compute_outputs(experiment, X_train)
    _, val_emb = compute_outputs(experiment, X_val)
    eval_emb = val_emb if args.split == "validation" else compute_outputs(experiment, X_eval)[1]

    # Compactness on the full 32-d embedding, using all rows.
    stats, centroids = compactness(train_emb, y_train, class_names)
    known_val = np.isin(y_val, class_names)
    sil_idx = sample_per_class(y_val[known_val], 1000, rng)
    silhouette = float(silhouette_score(val_emb[known_val][sil_idx], encode_known(y_val[known_val][sil_idx], class_names)))

    print(f"{tag}\n")
    print(f"{'class':<16}{'spread':>9}{'separation':>12}{'ratio':>8}  nearest")
    for name, row in stats.items():
        print(f"{name:<16}{row['spread']:>9.3f}{row['separation']:>12.3f}{row['ratio']:>8.3f}  {row['nearest_class']}")
    print(f"\nSilhouette (validation, known classes, Euclidean): {silhouette:.4f}")

    # Fit projections on a class-balanced sample of training rows only.
    train_idx = sample_per_class(y_train, args.max_per_class, rng)
    eval_idx = sample_per_class(y_eval, args.max_per_class, rng)
    centroid_matrix = np.stack([centroids[c] for c in class_names])

    methods = ["pca", "umap"] if args.method == "both" else [args.method]
    summary = {
        "experiment": {
            "dataset": experiment["dataset"],
            "feature_set": experiment["feature_set"],
            "loss_type": experiment["loss_type"],
            "checkpoint": experiment["checkpoint"],
            "checkpoint_epoch": experiment["checkpoint_epoch"],
        },
        "compactness": stats,
        "silhouette_validation_known": silhouette,
        "visualized_split": args.split,
        "visualized_split_sample_count": int(len(y_eval)),
        "visualized_split_class_counts": {
            str(name): int((y_eval == name).sum()) for name in sorted(set(y_eval))
        },
        "visualized_split_plotted_counts": {
            str(name): int((y_eval[eval_idx] == name).sum()) for name in sorted(set(y_eval[eval_idx]))
        },
        "projection_fit_split": "training",
        "projection_fit_uses_evaluation_labels": False,
    }

    for method in methods:
        if method == "pca":
            projector = PCA(n_components=2, random_state=args.seed).fit(train_emb[train_idx])
            explained = projector.explained_variance_ratio_
            subtitle = f"PCA (explained variance {explained[0]:.1%} + {explained[1]:.1%})"
            summary["pca_explained_variance"] = explained.tolist()
        else:
            import umap

            projector = umap.UMAP(n_neighbors=args.n_neighbors, min_dist=args.min_dist, random_state=args.seed).fit(train_emb[train_idx])
            subtitle = f"UMAP (n_neighbors={args.n_neighbors}, min_dist={args.min_dist})"

        train_2d = projector.transform(train_emb[train_idx])
        eval_2d = projector.transform(eval_emb[eval_idx])
        centroid_2d = dict(zip(class_names, projector.transform(centroid_matrix)))

        split_suffix = "" if args.split == "validation" else "_test"
        save_path = args.experiment / f"embedding{split_suffix}_{method}.png"
        plot_projection(train_2d, y_train[train_idx], eval_2d, y_eval[eval_idx], centroid_2d, class_names,
                        f"{tag} | {args.split} split | {subtitle}", save_path, show=not args.no_show,
                        eval_split=args.split)
        print(f"Saved {save_path}")

    stats_name = "embedding_stats.json" if args.split == "validation" else "embedding_test_stats.json"
    with open(args.experiment / stats_name, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
