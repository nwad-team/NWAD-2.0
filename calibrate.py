import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from utilis.experiment import (
    ANOMALY_LABEL,
    BENIGN_CLASS,
    PSEUDO_UNKNOWN_CLASS,
    UNKNOWN_LABEL,
    compute_outputs,
    encode_known,
    load_experiment,
    load_split,
)
from utilis.plots import (
    plot_outcome_table,
    plot_score_histograms,
    plot_tradeoff_curves,
)
from utilis.rejection import (
    METRICS,
    BenignReference,
    CentroidModel,
    apply_calibrated_rule,
    auroc,
    calibrate_rule,
    open_set_report,
    outcome_table,
    scores_from_logits,
    rule_tradeoff_curve,
    subset,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Calibrate rejection rules on known and DoS validation samples.")
    parser.add_argument("--experiment", type=Path, required=True, help="Experiment directory written by train.py --experiment-name.")
    parser.add_argument("--checkpoint", choices=["best", "last"], default="best")
    parser.add_argument("--metric", choices=METRICS, default="euclidean", help="Distance in embedding space (default: euclidean).")
    parser.add_argument("--mode", choices=["unknown", "anomaly"], default=None, help="Rejection mode (default: unknown).")
    parser.add_argument("--anomaly", action="store_true", help="Deprecated alias for --mode anomaly.")
    parser.add_argument("--uncertainty", choices=["confidence", "entropy"], default=None,help="Classifier uncertainty score (default: confidence; legacy --anomaly defaults to entropy).")
    parser.add_argument("--uncertainty-threshold", type=float, default=None,help="Fix the selected uncertainty threshold; accepts legacy --tau-c/--tau-h aliases.")
    parser.add_argument("--distance-threshold", type=float, default=None,help="Fix the selected geometric threshold; accepts legacy --tau-d/--tau-b aliases.")
    parser.add_argument("--tau-c", type=float, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--tau-h", type=float, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--tau-d", type=float, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--tau-b", type=float, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--max-frr", type=float, default=0.05, help="Budget for the threshold search: max share of known validation samples rejected/flagged (default: 0.05).")
    parser.add_argument("--scale-quantile", type=float, default=0.95, help="Distance unit: this quantile of a class's training distances to its centroid (default: 0.95).")
    parser.add_argument("--require-agreement", action="store_true", help="UNKNOWN mode ablation: also reject when the nearest centroid is not the predicted class.")
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--precision", type=str.upper, choices=["FP32", "FP16", "BF16"], default="FP32")
    parser.add_argument("--no-show", action="store_true", help="Save figures without opening windows.")

    args = parser.parse_args()

    if args.mode is None:
        args.mode = "anomaly" if args.anomaly or args.tau_h is not None or args.tau_b is not None else "unknown"
    elif args.anomaly and args.mode != "anomaly":
        parser.error("--anomaly cannot be combined with --mode unknown.")

    if args.uncertainty is None:
        args.uncertainty = "entropy" if args.anomaly or args.tau_h is not None else "confidence"
    if args.tau_c is not None and args.tau_h is not None:
        parser.error("Use only one legacy uncertainty threshold: --tau-c or --tau-h.")
    if args.mode == "unknown" and args.tau_h is not None:
        parser.error("--tau-h is the legacy ANOMALY uncertainty threshold; use --uncertainty-threshold for UNKNOWN mode.")
    if args.tau_c is not None and args.uncertainty != "confidence":
        parser.error("--tau-c is only valid with --uncertainty confidence.")
    if args.tau_h is not None and args.uncertainty != "entropy":
        parser.error("--tau-h is only valid with --uncertainty entropy.")
    legacy_u = args.tau_c if args.tau_c is not None else args.tau_h
    if args.uncertainty_threshold is not None and legacy_u is not None:
        parser.error("Do not combine --uncertainty-threshold with --tau-c/--tau-h.")
    args.uncertainty_threshold = args.uncertainty_threshold if args.uncertainty_threshold is not None else legacy_u

    if args.tau_d is not None and args.tau_b is not None:
        parser.error("Use only one legacy distance threshold: --tau-d or --tau-b.")
    if args.mode == "unknown" and args.tau_b is not None:
        parser.error("--tau-b is the legacy ANOMALY threshold; use --distance-threshold in the selected mode.")
    if args.mode == "anomaly" and args.tau_d is not None:
        parser.error("--tau-d is the legacy UNKNOWN threshold; use --distance-threshold in the selected mode.")
    legacy_d = args.tau_d if args.tau_d is not None else args.tau_b
    if args.distance_threshold is not None and legacy_d is not None:
        parser.error("Do not combine --distance-threshold with --tau-d/--tau-b.")
    args.distance_threshold = args.distance_threshold if args.distance_threshold is not None else legacy_d

    if args.uncertainty_threshold is not None and not 0.0 <= args.uncertainty_threshold <= 1.0:
        parser.error("--uncertainty-threshold must be in [0, 1].")
    if args.distance_threshold is not None and (not np.isfinite(args.distance_threshold) or args.distance_threshold < 0.0):
        parser.error("--distance-threshold must be a finite non-negative number.")
    if args.require_agreement and args.mode == "anomaly":
        parser.error("--require-agreement applies only to UNKNOWN predicted-class centroids.")
    if not 0.0 < args.max_frr < 1.0:
        parser.error("--max-frr must be in (0, 1)")
    if not 0.5 <= args.scale_quantile < 1.0:
        parser.error("--scale-quantile must be in [0.5, 1)")

    return args


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _calibrate(args, experiment, train_embeddings, train_labels, val_logits, val_embeddings, y_val):
    class_names = experiment["class_names"]
    scores = scores_from_logits(val_logits)
    if args.mode == "unknown":
        reference = CentroidModel(args.metric, quantile=args.scale_quantile).fit(
            train_embeddings, train_labels, len(class_names)
        )
        all_distances = reference.distances(val_embeddings)
        scores["dist_pred"] = all_distances[np.arange(len(scores["pred"])), scores["pred"]]
        scores["nearest"] = all_distances.argmin(axis=1)
        scores["agree"] = scores["nearest"] == scores["pred"]
        distance_key = "dist_pred"
        reference_payload = reference.to_dict()
        method_specs = {
            "uncertainty_only": (args.uncertainty, False),
            "distance_only": (None, True),
            "uncertainty_and_distance": (args.uncertainty, True),
        }
    else:
        if BENIGN_CLASS not in class_names:
            raise ValueError(f"ANOMALY mode requires {BENIGN_CLASS} to be a known class.")
        benign_idx = class_names.index(BENIGN_CLASS)
        reference = BenignReference(args.metric, quantile=args.scale_quantile).fit(
            train_embeddings[train_labels == benign_idx]
        )
        scores["dist_benign"] = reference.distance(val_embeddings)
        distance_key = "dist_benign"
        reference_payload = reference.to_dict()
        method_specs = {
            "uncertainty_only": (args.uncertainty, False),
            "benign_distance_only": (None, True),
            "uncertainty_and_benign_distance": (args.uncertainty, True),
        }

    known_mask = np.isin(y_val, class_names)
    pseudo_mask = y_val == PSEUDO_UNKNOWN_CLASS
    known_scores = {key: value[known_mask] for key, value in scores.items()}
    pseudo_scores = {key: value[pseudo_mask] for key, value in scores.items()}
    aurocs = auroc(known_scores, pseudo_scores)
    results = {}
    for method, (uncertainty, uses_distance) in method_specs.items():
        selection = calibrate_rule(
            known_scores, pseudo_scores, mode=args.mode, uncertainty=uncertainty,
            use_distance=uses_distance,
            distance_key=distance_key if uses_distance else None,
            max_frr=args.max_frr,
            uncertainty_threshold=args.uncertainty_threshold if uncertainty is not None else None,
            distance_threshold=args.distance_threshold if uses_distance else None,
            require_agreement=args.require_agreement,
        )
        if not selection["feasible"]:
            results[method] = selection
            continue

        thresholds = selection["thresholds"]
        u_name = None if uncertainty is None else (
            "confidence_threshold" if uncertainty == "confidence" else "normalized_entropy_threshold"
        )
        labels = apply_calibrated_rule(
            scores, class_names, args.mode, uncertainty,
            thresholds.get(u_name) if u_name else None,
            distance_key if uses_distance else None,
            thresholds.get("distance_threshold"), args.require_agreement,
        )
        selection["validation_report"] = open_set_report(
            y_val, labels, np.asarray(class_names, dtype=object)[scores["pred"]], class_names,
            reject_label=UNKNOWN_LABEL if args.mode == "unknown" else ANOMALY_LABEL,
        )
        selection["validation_outcomes"] = outcome_table(
            y_val, labels, class_names,
            reject_label=UNKNOWN_LABEL if args.mode == "unknown" else ANOMALY_LABEL,
        ).astype(int).to_dict(orient="index")
        results[method] = selection

    return scores, method_specs, results, reference_payload, aurocs, known_scores, pseudo_scores


def main():
    args = parse_args()
    experiment = load_experiment(args.experiment, args.checkpoint)
    class_names = experiment["class_names"]

    X_train, y_train = load_split(experiment, "train", real_rows_only=True)
    train_labels = encode_known(y_train, class_names)
    if np.any(train_labels < 0):
        raise ValueError("Training split contains classes outside the known set.")
    _, train_embeddings = compute_outputs(experiment, X_train, args.batch_size, args.precision)

    X_val, y_val = load_split(experiment, "validation")
    y_val = np.asarray(y_val, dtype=object)
    val_logits, val_embeddings = compute_outputs(experiment, X_val, args.batch_size, args.precision)
    known_mask = np.isin(y_val, class_names)
    pseudo_mask = y_val == PSEUDO_UNKNOWN_CLASS
    unexpected = sorted(set(y_val[~known_mask & ~pseudo_mask]))
    if unexpected:
        raise ValueError(f"Validation contains classes that are neither known nor DoS: {unexpected}")
    if not known_mask.any() or not pseudo_mask.any():
        raise ValueError("Validation must contain known classes and DoS pseudo-unknown samples.")

    args.uncertainty = args.uncertainty or "confidence"
    scores, method_specs, methods, reference, aurocs, known_scores, pseudo_scores = _calibrate(
        args, experiment, train_embeddings, train_labels, val_logits, val_embeddings, y_val
    )
    now = datetime.now().astimezone()
    run_id = now.strftime("%Y%m%dT%H%M%S%f%z")
    artifact_stem = f"rejection_v2_{args.mode}_{args.uncertainty}_{args.metric}_{run_id}"
    checkpoint_path = args.experiment / f"{args.checkpoint}.pt"

    payload = {
        "schema_version": 2,
        "created": now.isoformat(timespec="microseconds"),
        "mode": args.mode,
        "uncertainty_score": args.uncertainty,
        "validation_auroc": {
            "positive_class": PSEUDO_UNKNOWN_CLASS,
            "negative_population": "known validation classes",
            "score_direction": {
                "confidence": "lower confidence indicates DoS",
                "entropy": "higher normalized entropy indicates DoS",
                "distance": "higher geometric distance indicates DoS",
                "benign_distance": "higher distance from Benign indicates DoS",
            },
            "values": aurocs,
        },
        "model": {
            "type": "MLPClassifier",
            "experiment": str(args.experiment.resolve()),
            "dataset": experiment["dataset"],
            "feature_set": experiment["feature_set"],
            "loss_type": experiment["loss_type"],
            "config": experiment["config"],
            "checkpoint": args.checkpoint,
            "checkpoint_epoch": experiment["checkpoint_epoch"],
            "checkpoint_sha256": _sha256(checkpoint_path),
        },
        "class_names": class_names,
        "calibration": {
            "split": "validation",
            "pseudo_unknown_class": PSEUDO_UNKNOWN_CLASS,
            "known_sample_count": int(known_mask.sum()),
            "dos_sample_count": int(pseudo_mask.sum()),
            "max_known_false_rejection_rate": args.max_frr,
            "objective": "maximize DoS rejection subject to the global known validation FRR budget",
        },
        "distance_reference": {
            "type": "predicted_class_centroid" if args.mode == "unknown" else "benign_centroid",
            "metric": args.metric,
            "scale_quantile": args.scale_quantile,
            "parameters": reference,
        },
        "require_agreement": bool(args.require_agreement),
        "methods": methods,
    }
    out_json = args.experiment / f"{artifact_stem}.json"
    with out_json.open("x", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, allow_nan=False)

    # Save a mode- and score-aware trade-off plot and versioned outcome figures.
    curves, chosen = {}, {}
    for method, (uncertainty, uses_distance) in method_specs.items():
        result = methods.get(method, {})
        if not result.get("feasible"):
            continue
        distance_key = "dist_pred" if args.mode == "unknown" else "dist_benign"
        distance_threshold = result["thresholds"].get("distance_threshold") if uses_distance and uncertainty else None
        curves[method] = rule_tradeoff_curve(
            known_scores, pseudo_scores, mode=args.mode, uncertainty=uncertainty,
            distance_key=distance_key if uses_distance else None,
            distance_threshold=distance_threshold, require_agreement=args.require_agreement,
        )
        chosen[method] = (result["known_false_rejection"], result["pseudo_unknown_rejection"])
    auc_summary = " | ".join(
        f"{name} {value:.4f}" for name, value in aurocs.items()
    )
    print(f"AUROC known vs DoS | {auc_summary}")
    plot_tradeoff_curves(
        curves, chosen,
        title=f"{args.mode} / {args.uncertainty} | validation trade-off (AUROC: {auc_summary})",
        save_path=args.experiment / f"{artifact_stem}_tradeoff.png",
        show=not args.no_show,
        max_frr=args.max_frr,
    )

    combined_method = (
        "uncertainty_and_distance" if args.mode == "unknown"
        else "uncertainty_and_benign_distance"
    )
    combined_result = methods.get(combined_method, {})
    combined_thresholds = combined_result.get("thresholds", {}) if combined_result.get("feasible") else {}
    plot_score_histograms(
        known_scores,
        pseudo_scores,
        combined_thresholds,
        title=(
            f"Config {experiment['dataset']} | {experiment['loss_type']} | {args.metric} | "
            "validation scores (combined thresholds)"
        ),
        save_path=args.experiment / f"{artifact_stem}_scores.png",
        show=not args.no_show,
        uncertainty=args.uncertainty,
        mode=args.mode,
    )

    # Save versioned outcome figures without replacing prior experiment outputs.
    for method, result in methods.items():
        if not result.get("feasible"):
            continue
        rows = result["validation_outcomes"]
        table = pd.DataFrame.from_dict(rows, orient="index")
        plot_outcome_table(
            table, title=f"{args.mode} / {args.uncertainty} | {method} | validation calibration",
            save_path=args.experiment / f"{artifact_stem}_{method}.png",
            show=(not args.no_show) and method.endswith("distance"),
        )

    print(f"Mode: {args.mode} | Uncertainty: {args.uncertainty} | Metric: {args.metric}")
    print(f"Calibration samples: {known_mask.sum()} known, {pseudo_mask.sum()} DoS")
    for method, result in methods.items():
        if result.get("feasible"):
            print(f"{method}: FRR={result['known_false_rejection']:.2%}, DoS rejection={result['pseudo_unknown_rejection']:.2%}, thresholds={result['thresholds']}")
        else:
            print(f"{method}: no feasible thresholds under FRR <= {args.max_frr:.2%}")
    print(f"Saved new calibration artifact: {out_json}")


if __name__ == "__main__":
    main()
