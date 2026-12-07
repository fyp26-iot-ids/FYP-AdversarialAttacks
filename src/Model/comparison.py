"""Compare matched original and adversarial Zeek-style CSV files."""
import csv
import io
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from Model.detect import (
    MAX_ROWS,
    PREVIEW_ROWS,
    lightgbm_scores,
    mlp_scores,
)
from pre_processing.preprocess import FEATURE_COLUMNS, clean_features

THRESHOLD = 0.5
MODELS = {"lightgbm", "mlp"}


def read_labelled_csv(content: bytes, role: str) -> tuple[pd.DataFrame, np.ndarray]:
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{role} CSV must be UTF-8 encoded.") from exc

    header = next(csv.reader(io.StringIO(text)), [])
    if len(header) != len(set(header)):
        raise ValueError(f"{role} CSV has duplicate column names.")

    missing = [column for column in FEATURE_COLUMNS if column not in header]
    if missing:
        raise ValueError(
            f"{role} CSV is missing required feature columns: " + ", ".join(missing)
        )
    if "sample_id" not in header:
        raise ValueError(f"{role} CSV must contain sample_id.")

    label_columns = [name for name in ("label", "true_label") if name in header]
    if not label_columns:
        raise ValueError(f"{role} CSV must contain label or true_label.")

    try:
        frame = pd.read_csv(
            io.StringIO(text),
            dtype="string",
            na_filter=False,
            on_bad_lines="error",
            nrows=MAX_ROWS + 1,
        )
    except (ValueError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise ValueError(f"Cannot read {role} CSV: {exc}") from exc

    if frame.empty:
        raise ValueError(f"{role} CSV has no traffic rows.")
    if len(frame) > MAX_ROWS:
        raise ValueError(f"{role} CSV exceeds the {MAX_ROWS:,}-row limit.")
    if frame["sample_id"].eq("").any():
        raise ValueError(f"{role} CSV contains an empty sample_id.")
    if frame["sample_id"].duplicated().any():
        raise ValueError(f"{role} CSV contains duplicate sample_id values.")

    try:
        labels = pd.to_numeric(
            frame[label_columns[0]], errors="raise"
        ).to_numpy(dtype=float)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{role} labels must contain only 0 and 1.") from exc

    if not np.isfinite(labels).all() or not np.isin(labels, [0, 1]).all():
        raise ValueError(f"{role} labels must contain only 0 and 1.")

    return frame, labels.astype(np.int8)


def predict_frame(
    frame: pd.DataFrame,
    bundle: dict,
    model: str = "lightgbm",
    mlp_checkpoint_path: Path | None = None,
) -> np.ndarray:
    """Preprocess once and score with the selected frozen detector."""
    features = bundle["preprocessor"].transform(clean_features(frame))
    if list(features.columns) != bundle.get("feature_names"):
        raise ValueError("Model and preprocessing features do not match.")
    if list(features.columns) != FEATURE_COLUMNS:
        raise ValueError("The shared preprocessor feature order is incompatible.")
    values = features.to_numpy(dtype=np.float64)
    if values.shape[1] != 23 or not np.isfinite(values).all():
        raise ValueError("Prepared input must be a finite 23-feature matrix.")

    if model == "lightgbm":
        probabilities = lightgbm_scores(bundle, features)
    else:
        probabilities = mlp_scores(features, mlp_checkpoint_path)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if len(probabilities) != len(frame) or not np.isfinite(probabilities).all():
        raise ValueError("Model returned invalid predictions.")
    return probabilities


def summarize(labels: np.ndarray, probabilities: np.ndarray) -> dict:
    predictions = (probabilities >= THRESHOLD).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(
        labels, predictions, labels=[0, 1]
    ).ravel()

    normal_count = int((labels == 0).sum())
    attack_count = int((labels == 1).sum())
    scope = "mixed" if normal_count and attack_count else (
        "attack_only" if attack_count else "normal_only"
    )

    metrics = {
        "scope": scope,
        "label_counts": {"normal": normal_count, "attack": attack_count},
        "confusion_matrix": [
            [int(tn), int(fp)],
            [int(fn), int(tp)],
        ],
        "accuracy": None,
        "balanced_accuracy": None,
        "precision": None,
        "f1": None,
        "macro_f1": None,
        "attack_recall": None,
        "normal_recall": None,
    }

    if attack_count:
        metrics["attack_recall"] = float(
            recall_score(labels, predictions, pos_label=1, zero_division=0)
        )
    if normal_count:
        metrics["normal_recall"] = float(
            recall_score(labels, predictions, pos_label=0, zero_division=0)
        )

    if scope == "mixed":
        metrics.update({
            "accuracy": float(accuracy_score(labels, predictions)),
            "balanced_accuracy": float(
                balanced_accuracy_score(labels, predictions)
            ),
            "precision": float(
                precision_score(labels, predictions, zero_division=0)
            ),
            "f1": float(f1_score(labels, predictions, zero_division=0)),
            "macro_f1": float(
                f1_score(labels, predictions, average="macro", zero_division=0)
            ),
        })

    return {
        "total": int(len(labels)),
        "attacks": int(predictions.sum()),
        "normal": int(len(labels) - predictions.sum()),
        "metrics": metrics,
    }


def compare_csv(
    original_content: bytes,
    adversarial_content: bytes,
    bundle_path: Path,
    model: str = "lightgbm",
    mlp_checkpoint_path: Path | None = None,
) -> dict:
    """Evaluate one matched raw CSV pair without changing either file."""
    if model not in MODELS:
        raise ValueError("Model must be 'lightgbm' or 'mlp'.")
    if not bundle_path.is_file():
        raise FileNotFoundError("Detection model is not ready.")
    if model == "mlp" and (
        mlp_checkpoint_path is None or not mlp_checkpoint_path.is_file()
    ):
        raise FileNotFoundError("MLP checkpoint is not ready.")

    bundle = joblib.load(bundle_path)
    if not isinstance(bundle, dict) or bundle.get("version") != 1:
        raise ValueError("Incompatible detector artifact.")

    original, original_labels = read_labelled_csv(original_content, "Original")
    adversarial, adversarial_labels = read_labelled_csv(
        adversarial_content, "Adversarial"
    )

    if len(original) != len(adversarial):
        raise ValueError("Original and adversarial CSVs must have the same row count.")
    if not original["sample_id"].equals(adversarial["sample_id"]):
        raise ValueError("sample_id values and row order must match exactly.")
    if not np.array_equal(original_labels, adversarial_labels):
        raise ValueError("True labels must remain unchanged between the two CSVs.")

    normal_mask = original_labels == 0
    if normal_mask.any():
        original_normal = original.loc[
            normal_mask, FEATURE_COLUMNS
        ].reset_index(drop=True)
        adversarial_normal = adversarial.loc[
            normal_mask, FEATURE_COLUMNS
        ].reset_index(drop=True)
        if not original_normal.equals(adversarial_normal):
            raise ValueError("Normal rows must have identical feature values in both CSVs.")

    original_probabilities = predict_frame(
        original, bundle, model, mlp_checkpoint_path
    )
    adversarial_probabilities = predict_frame(
        adversarial, bundle, model, mlp_checkpoint_path
    )
    original_predictions = original_probabilities >= THRESHOLD
    adversarial_predictions = adversarial_probabilities >= THRESHOLD

    before = summarize(original_labels, original_probabilities)
    after = summarize(adversarial_labels, adversarial_probabilities)

    originally_detected = (original_labels == 1) & original_predictions
    evasions = originally_detected & ~adversarial_predictions
    new_detections = (original_labels == 1) & ~original_predictions & adversarial_predictions
    denominator = int(originally_detected.sum())

    comparison = {
        "matched_rows": int(len(original)),
        "originally_detected_attacks": denominator,
        "evasions": int(evasions.sum()),
        "evasion_rate": (
            float(evasions.sum() / denominator) if denominator else None
        ),
        "evasion_rate_denominator": "originally_detected_attacks",
        "new_attack_detections": int(new_detections.sum()),
        "attack_recall_drop": (
            before["metrics"]["attack_recall"] - after["metrics"]["attack_recall"]
            if before["metrics"]["attack_recall"] is not None
            else None
        ),
        "normal_rows_unchanged": True,
    }

    identifiers = [
        name for name in (
            "sample_id", "ts", "src_ip", "src_port",
            "dst_ip", "dst_port", "proto",
        )
        if name in original.columns
    ]
    rows = []
    preview = original[identifiers].iloc[:PREVIEW_ROWS]

    for index, values in enumerate(
        preview.itertuples(index=False, name=None)
    ):
        row = dict(zip(identifiers, map(str, values)))
        row.update({
            "row": index + 1,
            "true_label": int(original_labels[index]),
            "original_prediction": (
                "Attack" if original_predictions[index] else "Normal"
            ),
            "adversarial_prediction": (
                "Attack" if adversarial_predictions[index] else "Normal"
            ),
            "original_attack_probability": float(original_probabilities[index]),
            "adversarial_attack_probability": float(
                adversarial_probabilities[index]
            ),
            "evasion_success": bool(evasions[index]),
        })
        rows.append(row)

    return {
        "model": model,
        "detector_name": "LightGBM" if model == "lightgbm" else "MLP",
        "total": int(len(original)),
        "threshold": THRESHOLD,
        "before": before,
        "after": after,
        "comparison": comparison,
        "columns": identifiers,
        "rows": rows,
        "preview_count": len(rows),
        "evaluation_note": (
            "Both matched files were evaluated by the selected frozen detector. "
            "This comparison does not start PGD or training."
        ),
    }