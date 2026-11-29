import argparse
import hashlib
import json
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, roc_auc_score

from data.data_loading import get_processed_dataset_path
from utilis.experiment import ANOMALY_LABEL, PSEUDO_UNKNOWN_CLASS, UNKNOWN_LABEL, compute_outputs, load_experiment, load_split
from utilis.plots import plot_confusion_matrix, plot_outcome_table
from utilis.provenance import binary_decision_auc, checkpoint_metric_record
from utilis.rejection import (
    METHODS,
    METRICS,
    BenignReference,
    CentroidModel,
    apply_anomaly_rule,
    apply_calibrated_rule,
    apply_rule,
    compute_anomaly_scores,
    compute_scores,
    format_report,
    open_set_report,
    outcome_table,
    scores_from_logits,
    uncertainty_threshold_name,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a frozen MLP rejection calibration.")
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--mode", choices=["unknown", "anomaly"], default=None)
    parser.add_argument("--anomaly", action="store_true", help="Deprecated compatibility alias for --mode anomaly.")
    parser.add_argument("--uncertainty", choices=["confidence", "entropy"], default=None)
    parser.add_argument("--metric", choices=METRICS, default="euclidean")
    parser.add_argument("--calibration-file", type=Path, default=None,help="Specific calibration JSON; otherwise the newest matching calibration is used.")
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--final", action="store_true", help="Required for --split test.")
    parser.add_argument("--batch-size", "-b", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--precision", type=str.upper, choices=["FP32", "FP16", "BF16"], default="FP32")
    parser.add_argument("--cast", type=str.upper, choices=["FP32", "FP16", "BF16"], default=None)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    if args.mode is None:
        args.mode = "anomaly" if args.anomaly else "unknown"
    elif args.anomaly and args.mode != "anomaly":
        parser.error("--anomaly cannot be combined with --mode unknown.")
    if args.uncertainty is None:
        args.uncertainty = "entropy" if args.anomaly else "confidence"
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    if args.cast is not None and args.precision != "FP32":
        parser.error("--cast and --precision (autocast) cannot be used together.")
    if args.split == "test" and not args.final:
        parser.error("--split test requires --final after the protocol has been frozen.")
    return args


def _resolve_calibration(experiment_dir: Path, args):
    if args.calibration_file is not None:
        if not args.calibration_file.is_file():
            raise FileNotFoundError(args.calibration_file)
        return args.calibration_file
    pattern = f"rejection_v2_{args.mode}_{args.uncertainty}_{args.metric}_*.json"
    matches = sorted(experiment_dir.glob(pattern))
    if matches:
        return matches[-1]
    legacy_name = f"anomaly_{args.metric}.json" if args.mode == "anomaly" else f"rejection_{args.metric}.json"
    legacy = experiment_dir / legacy_name
    if legacy.is_file():
        return legacy
    raise FileNotFoundError(f"No matching calibration found in {experiment_dir}. Run calibrate.py on validation first.")


def _new_scores(args, calibration, experiment, X):
    logits, embeddings = compute_outputs(experiment, X, args.batch_size, args.precision, args.cast)
    scores = scores_from_logits(logits)
    reference = calibration["distance_reference"]
    if calibration["mode"] == "unknown":
        centroid_model = CentroidModel.from_dict(reference["parameters"])
        all_distances = centroid_model.distances(embeddings)
        scores["dist_pred"] = all_distances[np.arange(len(scores["pred"])), scores["pred"]]
        scores["nearest"] = all_distances.argmin(axis=1)
        scores["agree"] = scores["nearest"] == scores["pred"]
    else:
        benign_model = BenignReference.from_dict(reference["parameters"])
        scores["dist_benign"] = benign_model.distance(embeddings)
    return logits, embeddings, scores


def _evaluate_v2(y, scores, calibration, class_names):
    mode = calibration["mode"]
    uncertainty = calibration["uncertainty_score"]
    methods = calibration["methods"]
    distance_key = "dist_pred" if mode == "unknown" else "dist_benign"
    reject_label = UNKNOWN_LABEL if mode == "unknown" else ANOMALY_LABEL
    closed_labels = np.asarray(class_names, dtype=object)[scores["pred"]]
    results = {}
    decision_labels = {}
    for method, selection in methods.items():
        if not selection.get("feasible"):
            continue
        thresholds = selection["thresholds"]
        uses_uncertainty = method not in ("distance_only", "benign_distance_only")
        uses_distance = method not in ("uncertainty_only",)
        u_name = uncertainty_threshold_name(uncertainty) if uses_uncertainty else None
        labels = apply_calibrated_rule(
            scores, class_names, mode, uncertainty if uses_uncertainty else None,
            thresholds.get(u_name) if u_name else None,
            distance_key if uses_distance else None,
            thresholds.get("distance_threshold"),
            calibration.get("require_agreement", False),
        )
        decision_labels[method] = labels
        report = open_set_report(y, labels, closed_labels, class_names, reject_label=reject_label)
        table = outcome_table(y, labels, class_names, reject_label=reject_label)
        results[method] = {
            "uncertainty_score": uncertainty if uses_uncertainty else None,
            "thresholds": thresholds,
            "report": report,
            "outcomes": table.astype(int).to_dict(orient="index"),
        }
    return closed_labels, reject_label, results, decision_labels


def _evaluate_legacy(y, logits, embeddings, calibration, args, class_names):
    if calibration["checkpoint"] not in ("best", "last"):
        raise RuntimeError("Legacy calibration has an unsupported checkpoint name.")
    reject_label = ANOMALY_LABEL if calibration.get("mode") == "anomaly" else UNKNOWN_LABEL
    if calibration.get("mode") == "anomaly":
        scores = compute_anomaly_scores(logits, embeddings, BenignReference.from_dict(calibration["benign_reference"]))
        method = "anomaly"
        selection = calibration["methods"][method]
        labels = apply_anomaly_rule(scores, class_names, selection["tau_h"], selection["tau_b"])
        items = [(method, selection, labels)]
    else:
        scores = compute_scores(logits, embeddings, CentroidModel.from_dict(calibration["centroids"]))
        items = []
        for method in METHODS:
            selection = calibration["methods"][method]
            if selection.get("feasible"):
                labels = apply_rule(scores, class_names, method, selection["tau_c"], selection["tau_d"],
                                    calibration.get("require_agreement", False))
                items.append((method, selection, labels))
    closed_labels = np.asarray(class_names, dtype=object)[scores["pred"]]
    results = {}
    decision_labels = {}
    for method, selection, labels in items:
        decision_labels[method] = labels
        report = open_set_report(y, labels, closed_labels, class_names, reject_label=reject_label)
        table = outcome_table(y, labels, class_names, reject_label=reject_label)
        results[method] = {"thresholds": selection, "report": report,
                           "outcomes": table.astype(int).to_dict(orient="index")}
    return closed_labels, reject_label, results, decision_labels, scores


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _make_run_directory(experiment_dir: Path, split: str):
    """Use a fresh directory for final-test artifacts so plots cannot overwrite."""
    if split != "test":
        now = datetime.now().astimezone()
        return experiment_dir, now.strftime("%Y%m%dT%H%M%S%f%z"), now.isoformat(timespec="microseconds")

    parent = experiment_dir / "test_results"
    parent.mkdir(parents=True, exist_ok=True)
    while True:
        now = datetime.now().astimezone()
        run_id = now.strftime("%Y%m%dT%H%M%S%f%z")
        output_dir = parent / run_id
        try:
            output_dir.mkdir(exist_ok=False)
        except FileExistsError:
            continue
        return output_dir, run_id, now.isoformat(timespec="microseconds")


def _audit_counts(y, final_labels, class_names, reject_label):
    y = np.asarray(y, dtype=object)
    final_labels = np.asarray(final_labels, dtype=object)
    known = np.isin(y, class_names)
    dos = y == PSEUDO_UNKNOWN_CLASS
    heldout = ~known & ~dos
    rejected = final_labels == reject_label

    def group(mask):
        count = int(mask.sum())
        rejected_count = int((mask & rejected).sum())
        accepted_count = count - rejected_count
        return {
            "sample_count": count,
            "rejected_count": rejected_count,
            "accepted_count": accepted_count,
            "rejection_rate": rejected_count / count if count else None,
        }

    per_unknown_category = {}
    for category in sorted(set(y[~known])):
        per_unknown_category[str(category)] = group(y == category)

    return {
        "total": group(np.ones(len(y), dtype=bool)),
        "known": group(known),
        "pseudo_unknown_DoS": group(dos),
        "heldout_attacks_excluding_DoS": group(heldout),
        "per_unknown_category": per_unknown_category,
    }


def _test_auroc(y, scores, class_names, combined_rejected=None):
    """Post-hoc continuous-score AUROC plus a separately named binary decision AUC."""
    y = np.asarray(y, dtype=object)
    known = np.isin(y, class_names)
    unknown = ~known
    if not known.any() or not unknown.any():
        return {
            "aggregate_known_vs_all_unknown": None,
            "per_unknown_category_vs_known": {},
            "undefined_reason": "AUROC requires at least one known and one unknown sample.",
        }

    confidence_values = scores["confidence"] if "confidence" in scores else scores["conf"]
    confidence = np.asarray(confidence_values, dtype=np.float64)
    distance_key = "dist_pred" if "dist_pred" in scores else "dist_benign"
    distance = np.asarray(scores[distance_key], dtype=np.float64)
    target = unknown.astype(np.int8)
    aggregate = {
        "negative_population": "known test classes",
        "positive_population": "all non-known test categories, including DoS",
        "known_sample_count": int(known.sum()),
        "unknown_sample_count": int(unknown.sum()),
        "confidence_unknownness_score": "1 - maximum softmax confidence",
        "confidence_auroc": float(roc_auc_score(target, 1.0 - confidence)),
        "distance_score": distance_key,
        "distance_auroc": float(roc_auc_score(target, distance)),
    }

    per_category = {}
    for category in sorted(set(y[unknown])):
        positive = y == category
        selected = known | positive
        category_target = positive[selected].astype(np.int8)
        if not known[selected].any() or not positive[selected].any():
            continue
        per_category[str(category)] = {
            "negative_population": "known test classes",
            "positive_category": str(category),
            "known_sample_count": int(known[selected].sum()),
            "category_sample_count": int(positive.sum()),
            "confidence_auroc": float(roc_auc_score(category_target, 1.0 - confidence[selected])),
            "distance_auroc": float(roc_auc_score(category_target, distance[selected])),
        }
    combined_binary = None
    if combined_rejected is not None:
        combined_rejected = np.asarray(combined_rejected, dtype=bool)
        if len(combined_rejected) != len(y):
            raise ValueError("Combined rejection decisions are not aligned with test labels.")
        combined_binary = {
            "score_definition": "1 for rejected by the combined rule; 0 for accepted",
            "metric_type": "binary-decision AUROC at the calibrated operating point",
            "unknown_positive_count": int(np.sum(unknown & combined_rejected)),
            "unknown_sample_count": int(unknown.sum()),
            "known_accepted_count": int(np.sum(known & ~combined_rejected)),
            "known_sample_count": int(known.sum()),
            "auroc": binary_decision_auc(unknown, combined_rejected),
        }

    return {
        "aggregate_known_vs_all_unknown": aggregate,
        "per_unknown_category_vs_known": per_category,
        # Retained for schema compatibility: this implementation has no
        # continuous combined score. The binary operating-point AUROC above
        # must not be interpreted as a continuous ranking metric.
        "combined_auroc": None,
        "combined_decision_binary_auroc": combined_binary,
    }


def _sample_predictions(X, y, closed_labels, scores, decision_labels, reject_label, class_names, mode, uncertainty):
    y = np.asarray(y, dtype=object)
    if len(X) != len(y) or not np.array_equal(X.index.to_numpy(), np.arange(len(y))):
        raise RuntimeError("Test features and labels do not retain the original zero-based CSV row order.")
    n = len(y)
    arrays = [closed_labels, scores["confidence"], scores["probabilities"]]
    arrays.extend([scores["dist_pred"] if mode == "unknown" else scores["dist_benign"]])
    arrays.extend(decision_labels.values())
    if any(len(values) != n for values in arrays):
        raise RuntimeError("A test prediction/score array is not aligned with the test labels.")

    frame = pd.DataFrame({
        "test_row_index": X.index.to_numpy(),
        "ground_truth_attack_category": y,
        "predicted_known_class_before_rejection": closed_labels,
        "maximum_softmax_confidence": scores["confidence"],
        "normalized_distance_to_predicted_class_centroid": scores.get("dist_pred"),
    })
    if mode != "unknown":
        frame["normalized_distance_to_predicted_class_centroid"] = np.nan
        frame["normalized_distance_to_benign_centroid"] = scores["dist_benign"]

    method_columns = {}
    if mode == "unknown":
        uncertainty_name = "confidence_only" if uncertainty == "confidence" else "entropy_only"
        method_columns = {
            "uncertainty_only": f"{uncertainty_name}_rejected_as_UNKNOWN",
            "confidence": "confidence_only_rejected_as_UNKNOWN",
            "distance_only": "distance_only_rejected_as_UNKNOWN",
            "distance": "distance_only_rejected_as_UNKNOWN",
            "uncertainty_and_distance": "combined_rejected_as_UNKNOWN",
            "combined": "combined_rejected_as_UNKNOWN",
        }
    else:
        method_columns = {
            "uncertainty_only": f"{uncertainty}_only_flagged_as_ANOMALY",
            "benign_distance_only": "benign_distance_only_flagged_as_ANOMALY",
            "uncertainty_and_benign_distance": "combined_flagged_as_ANOMALY",
        }
    for method, labels in decision_labels.items():
        column = method_columns.get(method, f"{method}_rejected_as_{reject_label}")
        frame[column] = np.asarray(labels, dtype=object) == reject_label

    for index, class_name in enumerate(class_names):
        frame[f"probability__{class_name}"] = scores["probabilities"][:, index]
    return frame


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    calibration_path = _resolve_calibration(args.experiment, args)
    calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
    checkpoint_sha256 = None
    if calibration.get("schema_version") == 2:
        if calibration["mode"] != args.mode or calibration["uncertainty_score"] != args.uncertainty:
            raise RuntimeError("The selected calibration does not match --mode/--uncertainty.")
        experiment = load_experiment(args.experiment, calibration["model"]["checkpoint"])
        if experiment["checkpoint_epoch"] != calibration["model"]["checkpoint_epoch"]:
            raise RuntimeError("The checkpoint epoch differs from the calibration metadata.")
        model_identity = calibration["model"]
        if (experiment["dataset"] != model_identity["dataset"]
                or experiment["feature_set"] != model_identity["feature_set"]
                or experiment["loss_type"] != model_identity["loss_type"]
                or experiment["class_names"] != calibration["class_names"]):
            raise RuntimeError("The experiment configuration differs from the calibration metadata.")
        checkpoint_path = args.experiment / f"{model_identity['checkpoint']}.pt"
        checkpoint_sha256 = _sha256_file(checkpoint_path)
        if checkpoint_sha256 != model_identity["checkpoint_sha256"]:
            raise RuntimeError("The checkpoint file differs from the calibrated model weights.")
        if calibration["distance_reference"]["metric"] != args.metric:
            raise RuntimeError("The requested distance metric differs from the calibration metadata.")
        logits = None
    else:
        experiment = load_experiment(args.experiment, calibration["checkpoint"])
        if experiment["checkpoint_epoch"] != calibration["checkpoint_epoch"]:
            raise RuntimeError("The checkpoint epoch differs from the legacy calibration metadata.")
        if args.mode == "unknown" and args.uncertainty != "confidence":
            raise RuntimeError("Legacy UNKNOWN calibrations contain confidence thresholds only.")
        if args.mode == "anomaly" and args.uncertainty != "entropy":
            raise RuntimeError("Legacy ANOMALY calibrations contain entropy thresholds only.")
        checkpoint_sha256 = _sha256_file(args.experiment / f"{calibration['checkpoint']}.pt")

    class_names = experiment["class_names"]
    checkpoint_metrics = checkpoint_metric_record(
        args.experiment / "history.csv",
        experiment["checkpoint_epoch"],
        experiment.get("checkpoint_val_macro_f1"),
        experiment.get("best_val_macro_f1"),
    )
    X, y = load_split(experiment, args.split)
    source_row_index = X.index.to_numpy(copy=True)
    if not np.array_equal(source_row_index, y.index.to_numpy()):
        raise RuntimeError("Test features and labels have different source row indices.")
    y = np.asarray(y, dtype=object)
    if calibration.get("schema_version") == 2:
        logits, embeddings, scores = _new_scores(args, calibration, experiment, X)
        closed_labels, reject_label, results, decision_labels = _evaluate_v2(y, scores, calibration, class_names)
    else:
        logits, embeddings = compute_outputs(experiment, X, args.batch_size, args.precision, args.cast)
        closed_labels, reject_label, results, decision_labels, legacy_scores = _evaluate_legacy(
            y, logits, embeddings, calibration, args, class_names
        )
        scores = {**scores_from_logits(logits), **legacy_scores}

    if len(logits) != len(y) or len(embeddings) != len(y):
        raise RuntimeError("Model outputs are not aligned with the test rows.")
    test_auroc = None
    prediction_frame = None
    if args.split == "test":
        for method, result in results.items():
            result["report"]["audit_counts"] = _audit_counts(
                y, decision_labels[method], class_names, reject_label
            )
        combined_labels = decision_labels.get("uncertainty_and_distance")
        combined_rejected = (
            np.asarray(combined_labels, dtype=object) == reject_label
            if combined_labels is not None and args.mode == "unknown" else None
        )
        test_auroc = _test_auroc(y, scores, class_names, combined_rejected)
        if args.mode == "unknown":
            required = {"uncertainty_only", "distance_only", "uncertainty_and_distance"}
            if not required.issubset(decision_labels):
                raise RuntimeError(f"Calibration is missing required UNKNOWN methods: {sorted(required - set(decision_labels))}")
        prediction_frame = _sample_predictions(
            X, y, closed_labels, scores, decision_labels, reject_label, class_names, args.mode,
            args.uncertainty,
        )

    print(f"Experiment: {args.experiment} | {calibration.get('model', {}).get('checkpoint', calibration.get('checkpoint'))} | {args.mode}/{args.uncertainty}")
    print(f"Split: {args.split} | Samples: {len(y)} | Device: {experiment['device']} | Calibration: {calibration_path.name}")
    print("\nClass counts:")
    print(pd.Series(y).value_counts().to_string())
    known = np.isin(y, class_names)
    heldout_unknown_categories = sorted(
        str(name) for name in set(y) - set(class_names) - {PSEUDO_UNKNOWN_CLASS}
    )
    if args.split == "test":
        print("\nHeld-out unknown categories in test (kept as separate true labels):")
        if heldout_unknown_categories:
            for category in heldout_unknown_categories:
                count = int(np.sum(y == category))
                print(f"  {category}: {count}")
        else:
            print("  None present in this test split.")
        pseudo_count = int(np.sum(y == PSEUDO_UNKNOWN_CLASS))
        print(f"  {PSEUDO_UNKNOWN_CLASS} (calibration pseudo-unknown category): {pseudo_count}")
    print("\nClosed-set report on known samples:")
    print(classification_report(y[known], closed_labels[known], labels=class_names, digits=4, zero_division=0))

    output_dir, run_id, created_at = _make_run_directory(args.experiment, args.split)
    class_index = {name: index for index, name in enumerate(class_names)}
    plot_confusion_matrix(
        y_true=[class_index[label] for label in y[known]],
        y_pred=[class_index[label] for label in closed_labels[known]],
        class_names=class_names,
        title=f"{args.mode} | {args.split}, known classes before rejection",
        save_path=output_dir / f"results_v2_{args.split}_{args.mode}_{args.uncertainty}_{args.metric}_closed_{run_id}.png",
        show=not args.no_show,
    )
    for method, result in results.items():
        print(f"\n[{method}]")
        print(format_report(result["report"]))
        if args.split == "test":
            category_rows = []
            for category in heldout_unknown_categories:
                item = result["report"]["by_category"][category]
                category_rows.append({
                    "category": category,
                    "n": item["sample_count"],
                    "rejected": item["rejected_count"],
                    "false_accepted": item["false_acceptance_count"],
                    "rejection_rate": item["rejection_rate"],
                    "false_acceptance_rate": item["false_acceptance_rate"],
                })
            if category_rows:
                print("\nPer-category held-out unknown outcomes:")
                print(pd.DataFrame(category_rows).to_string(index=False, formatters={
                    "rejection_rate": "{:.2%}".format,
                    "false_acceptance_rate": "{:.2%}".format,
                }))
        print(pd.DataFrame.from_dict(result["outcomes"], orient="index").to_string())
        table = pd.DataFrame.from_dict(result["outcomes"], orient="index")
        plot_outcome_table(
            table, title=f"{experiment['dataset']} | {args.split} | {method} | {args.uncertainty}",
            save_path=output_dir / f"results_v2_{args.split}_{args.mode}_{args.uncertainty}_{args.metric}_{method}_{run_id}.png",
            show=(not args.no_show) and method in ("uncertainty_and_distance", "uncertainty_and_benign_distance"),
        )

    prediction_csv = None
    if prediction_frame is not None:
        prediction_csv = output_dir / f"test_predictions_{experiment['dataset']}_{experiment['loss_type']}_{run_id}.csv"
        with prediction_csv.open("x", encoding="utf-8", newline="") as file:
            prediction_frame.to_csv(file, index=False)

    test_split_path = get_processed_dataset_path(experiment["dataset"], args.split)
    method_thresholds = {
        method: result["thresholds"] for method, result in results.items()
    }
    output = output_dir / f"results_v2_{args.split}_{args.mode}_{args.uncertainty}_{args.metric}_{run_id}.json"
    with output.open("x", encoding="utf-8") as f:
        json.dump({
            "schema_version": 2,
            "split": args.split,
            "created_at": created_at,
            "run_id": run_id,
            "experiment": {
                "dataset": experiment["dataset"],
                "feature_set": experiment["feature_set"],
                "loss_type": experiment["loss_type"],
                "checkpoint": experiment["checkpoint"],
                "checkpoint_filename": f"{experiment['checkpoint']}.pt",
                "checkpoint_epoch": experiment["checkpoint_epoch"],
                "checkpoint_sha256": checkpoint_sha256,
                "training_config": experiment["config"],
            },
            "checkpoint_metrics": checkpoint_metrics,
            "split_inventory": {
                "sample_count": int(len(y)),
                "class_counts": {str(name): int(np.sum(y == name)) for name in sorted(set(y))},
                "known_classes": list(class_names),
                "heldout_unknown_categories": heldout_unknown_categories,
                "pseudo_unknown_category": PSEUDO_UNKNOWN_CLASS,
                "test_split_filename": str(test_split_path),
                "test_split_sha256": _sha256_file(test_split_path) if args.split == "test" else None,
                "test_row_index_definition": "zero-based data-record ordinal in the CSV; header excluded",
            },
            "execution": {
                "random_seed": args.seed,
                "batch_size": args.batch_size,
                "precision": args.precision,
                "cast": args.cast,
                "device": str(experiment["device"]),
            },
            "mode": args.mode,
            "uncertainty_score": args.uncertainty,
            "calibration_file": str(calibration_path),
            "calibration_sha256": _sha256_file(calibration_path),
            "distance_reference": {
                key: calibration.get("distance_reference", {}).get(key)
                for key in ("type", "metric", "scale_quantile")
            } if calibration.get("distance_reference") else None,
            "thresholds_by_method": method_thresholds,
            "test_auroc": test_auroc,
            "prediction_csv": str(prediction_csv) if prediction_csv else None,
            "results": results,
        }, f, indent=2, allow_nan=False)
    print(f"\nSaved evaluation report: {output}")
    if prediction_csv is not None:
        print(f"Saved per-sample predictions: {prediction_csv}")


if __name__ == "__main__":
    main()
