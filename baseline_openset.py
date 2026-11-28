import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from data.data_loading import CONFIG_CLASSES, load_processed_split
from utilis.experiment import PSEUDO_UNKNOWN_CLASS, UNKNOWN_LABEL
from utilis.plots import plot_outcome_table
from utilis.rejection import (
    apply_calibrated_rule,
    apply_rule,
    calibrate_rule,
    format_report,
    open_set_report,
    outcome_table,
    scores_from_probabilities,
    subset,
    uncertainty_threshold_name,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Calibrate probability-based open-set rejection for classical baselines.")
    parser.add_argument("--dataset", choices=list(CONFIG_CLASSES), required=True)
    parser.add_argument("--feature-set", choices=["behavioral", "shortcut", "combined"], default="behavioral")
    parser.add_argument("--model", choices=["random-forest", "logistic-regression"], required=True)
    parser.add_argument("--mode", choices=["unknown", "anomaly"], default="unknown",help="Only UNKNOWN mode is supported; ANOMALY needs an MLP Benign embedding reference.")
    parser.add_argument("--uncertainty", choices=["confidence", "entropy"], default="confidence")
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--final", action="store_true", help="Required for --split test.")
    parser.add_argument("--max-frr", type=float, default=0.05)
    parser.add_argument("--root", type=Path, default=Path("results") / "baselines")
    parser.add_argument("--calibration-file", type=Path, default=None,help="Specific v2 calibration JSON to apply on test; otherwise use latest matching calibration.")
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    if args.mode != "unknown":
        parser.error("Classical baselines support probability-only UNKNOWN rejection; ANOMALY needs MLP embeddings.")
    if args.split == "test" and not args.final:
        parser.error("--split test requires --final. Calibrate on validation first.")
    if not 0.0 < args.max_frr < 1.0:
        parser.error("--max-frr must be in (0, 1).")
    return args


def confidence_scores(model, preprocessor, X):
    X_processed = np.asarray(preprocessor.transform(X), dtype=np.float32)
    return scores_from_probabilities(model.predict_proba(X_processed))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _resolve_calibration(model_dir: Path, uncertainty: str, explicit_path: Path | None):
    if explicit_path is not None:
        if not explicit_path.is_file():
            raise FileNotFoundError(explicit_path)
        return explicit_path
    matches = sorted(model_dir.glob(f"rejection_v2_unknown_{uncertainty}_*.json"))
    if matches:
        return matches[-1]
    # Backward compatibility for the historical confidence-only format.
    legacy = model_dir / "rejection_confidence.json"
    if uncertainty == "confidence" and legacy.is_file():
        return legacy
    raise FileNotFoundError(f"No calibration for {uncertainty} under {model_dir}. Calibrate on validation first.")


def _evaluate(scores, y, class_names, uncertainty, selection):
    threshold_key = uncertainty_threshold_name(uncertainty)
    threshold = selection["thresholds"][threshold_key]
    labels = apply_calibrated_rule(scores, class_names, "unknown", uncertainty, threshold)
    closed_labels = np.asarray(class_names, dtype=object)[scores["pred"]]
    report = open_set_report(y, labels, closed_labels, class_names)
    table = outcome_table(y, labels, class_names)
    return labels, report, table


def main():
    args = parse_args()
    class_names = CONFIG_CLASSES[args.dataset]
    model_dir = args.root / args.dataset / args.feature_set / args.model
    model_path = model_dir / "model.joblib"
    metrics_path = model_dir / "metrics.json"
    model = joblib.load(model_path)
    preprocessor = joblib.load(model_dir / "preprocessor.joblib")

    if list(model.classes_) != list(range(len(class_names))):
        raise RuntimeError(f"Model classes {model.classes_} do not match {class_names}.")
    if not hasattr(model, "predict_proba"):
        raise TypeError(f"{args.model} does not expose predict_proba().")

    if args.split == "validation":
        X, y = load_processed_split(args.dataset, "validation", args.feature_set)
        y = np.asarray(y, dtype=object)
        scores = confidence_scores(model, preprocessor, X)
        known_mask = np.isin(y, class_names)
        dos_mask = y == PSEUDO_UNKNOWN_CLASS
        if not known_mask.any() or not dos_mask.any():
            raise ValueError("Validation must contain known classes and DoS pseudo-unknown samples.")
        selection = calibrate_rule(
            subset(scores, known_mask), subset(scores, dos_mask), mode="unknown",
            uncertainty=args.uncertainty, use_distance=False, distance_key=None,
            max_frr=args.max_frr,
        )
        if not selection["feasible"]:
            raise RuntimeError("No feasible uncertainty threshold under the requested FRR budget.")

        _, report, table = _evaluate(scores, y, class_names, args.uncertainty, selection)
        selection["validation_report"] = report
        selection["validation_outcomes"] = table.astype(int).to_dict(orient="index")
        now = datetime.now().astimezone()
        run_id = now.strftime("%Y%m%dT%H%M%S%f%z")
        calibration = {
            "schema_version": 2,
            "created": now.isoformat(timespec="microseconds"),
            "mode": "unknown",
            "uncertainty_score": args.uncertainty,
            "model": {
                "type": args.model,
                "path": str(model_path.resolve()),
                "sha256": _sha256(model_path),
                "configuration": _json_safe(model.get_params(deep=False)),
                "training_metadata": json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.is_file() else None,
            },
            "dataset": args.dataset,
            "feature_set": args.feature_set,
            "class_names": class_names,
            "calibration": {
                "split": "validation",
                "pseudo_unknown_class": PSEUDO_UNKNOWN_CLASS,
                "known_sample_count": int(known_mask.sum()),
                "dos_sample_count": int(dos_mask.sum()),
                "max_known_false_rejection_rate": args.max_frr,
                "objective": "maximize DoS rejection subject to the global known validation FRR budget",
            },
            "method": "uncertainty_only",
            "selection": selection,
        }
        calibration_path = model_dir / f"rejection_v2_unknown_{args.uncertainty}_{run_id}.json"
        with calibration_path.open("x", encoding="utf-8") as f:
            json.dump(calibration, f, indent=2, allow_nan=False)
    else:
        calibration_path = _resolve_calibration(model_dir, args.uncertainty, args.calibration_file)
        calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
        X, y = load_processed_split(args.dataset, "test", args.feature_set)
        y = np.asarray(y, dtype=object)
        scores = confidence_scores(model, preprocessor, X)
        if calibration.get("schema_version") == 2:
            if (calibration["dataset"] != args.dataset
                    or calibration["feature_set"] != args.feature_set
                    or calibration["model"]["type"] != args.model):
                raise RuntimeError("The selected calibration uses a different model or data configuration.")
            if calibration["model"]["sha256"] != _sha256(model_path):
                raise RuntimeError("The baseline model differs from the model used for calibration.")
            selection = calibration["selection"]
            if calibration["uncertainty_score"] != args.uncertainty:
                raise RuntimeError("The selected calibration uses a different uncertainty score.")
        else:
            if args.uncertainty != "confidence":
                raise RuntimeError("Legacy baseline calibrations only contain confidence thresholds.")
            selection = {
                "thresholds": {"confidence_threshold": calibration["selection"]["tau_c"]}
            }

    if calibration.get("schema_version") == 2:
        _, report, table = _evaluate(scores, y, class_names, args.uncertainty, selection)
    else:
        final_labels = apply_rule(scores, class_names, "confidence", selection["thresholds"]["confidence_threshold"], np.inf)
        closed_labels = np.asarray(class_names, dtype=object)[scores["pred"]]
        report = open_set_report(y, final_labels, closed_labels, class_names)
        table = outcome_table(y, final_labels, class_names)

    if args.split == "validation":
        calibration_counts = calibration["calibration"]
        selection_counts = selection.get("sample_counts", {})
        known_count = selection_counts.get("known_validation", calibration_counts["known_sample_count"])
        dos_count = selection_counts.get("dos_pseudo_unknown_validation", calibration_counts["dos_sample_count"])
        print(f"Mode: unknown | Uncertainty: {args.uncertainty} | Model: {args.model}")
        print(f"Calibration samples: {known_count} known, {dos_count} DoS")
        print(
            "uncertainty_only: "
            f"FRR={selection['known_false_rejection']:.2%}, "
            f"DoS rejection={selection['pseudo_unknown_rejection']:.2%}, "
            f"thresholds={selection['thresholds']}"
        )
    else:
        print(f"\n{args.model} | Config {args.dataset} | {args.feature_set} | test | {args.uncertainty}")
    print(pd.Series(y).value_counts().to_string())
    print(format_report(report))
    print(table.to_string())

    now = datetime.now().astimezone()
    run_id = now.strftime("%Y%m%dT%H%M%S%f%z")
    if args.split == "validation":
        result_stem = f"results_v2_validation_unknown_{args.uncertainty}_{run_id}"
        table_path = calibration_path.with_name(f"{calibration_path.stem}_outcomes.png")
    else:
        result_stem = f"results_v2_test_unknown_{args.uncertainty}_{run_id}"
        table_path = model_dir / f"test_outcomes_v2_unknown_{args.uncertainty}_{run_id}.png"
    plot_outcome_table(table, title=f"{args.model} | {args.dataset} | {args.split} | {args.uncertainty}",
                       save_path=table_path, show=not args.no_show)
    result_path = model_dir / f"{result_stem}.json"
    with result_path.open("x", encoding="utf-8") as f:
        json.dump({
            "schema_version": 2,
            "split": args.split,
            "mode": "unknown",
            "uncertainty_score": args.uncertainty,
            "calibration_file": calibration_path.name,
            "report": report,
            "outcomes": table.astype(int).to_dict(orient="index"),
        }, f, indent=2, allow_nan=False)
    print(f"\nCalibration: {calibration_path.name} | Results: {result_path.name}")


if __name__ == "__main__":
    main()
