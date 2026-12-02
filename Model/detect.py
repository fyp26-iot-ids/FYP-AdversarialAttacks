"""Predict binary intrusion labels for Zeek-style CSV data using a trained bundle."""
import csv
import io
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from pre_processing.preprocess import FEATURE_COLUMNS, clean_features

MAX_ROWS = 50000


def predict_csv(content: bytes, bundle_path: Path) -> dict:
    if not bundle_path.is_file():
        raise FileNotFoundError("Detection model is not ready. Run training to create a model and matching preprocessor.")
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("CSV must be UTF-8 encoded.") from exc
    header = next(csv.reader(io.StringIO(text)), [])
    if len(header) != len(set(header)):
        raise ValueError("CSV has duplicate column names.")
    missing = [column for column in FEATURE_COLUMNS if column not in header]
    if missing:
        raise ValueError("Missing required feature columns: " + ", ".join(missing))
    try:
        frame = pd.read_csv(io.StringIO(text), dtype="string", na_filter=False,
                            on_bad_lines="error", nrows=MAX_ROWS + 1)
    except (ValueError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise ValueError(f"Cannot read CSV: {exc}") from exc
    if frame.empty:
        raise ValueError("The CSV has no traffic rows.")
    if len(frame) > MAX_ROWS:
        raise ValueError(f"The CSV exceeds the {MAX_ROWS:,}-row limit. Split it into smaller files.")
    bundle = joblib.load(bundle_path)
    if not isinstance(bundle, dict) or bundle.get("version") != 1:
        raise ValueError("Incompatible detector artifact; retrain the model.")
    features = bundle["preprocessor"].transform(clean_features(frame))
    if list(features.columns) != bundle.get("feature_names"):
        raise ValueError("Model and preprocessing features do not match; retrain the model.")
    probabilities = bundle["model"].predict_proba(features)[:, 1]
    if len(probabilities) != len(frame) or not np.isfinite(probabilities).all():
        raise ValueError("Model returned invalid predictions.")
    rows = []
    identifiers = [name for name in ("ts", "src_ip", "src_port", "dst_ip", "dst_port", "proto") if name in frame]
    for index, (values, score) in enumerate(zip(frame[identifiers].itertuples(index=False, name=None), probabilities)):
        row = dict(zip(identifiers, map(str, values)))
        row.update(row=index + 1, prediction="Attack" if score >= .5 else "Normal", attack_probability=float(score))
        rows.append(row)
    attacks = sum(row["prediction"] == "Attack" for row in rows)
    return {"total": len(rows), "attacks": attacks, "normal": len(rows)-attacks,
            "threshold": 0.5, "columns": identifiers, "rows": rows}
