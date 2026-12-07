"""Predict binary intrusion labels using LightGBM or the verified frozen MLP."""
import csv
import hashlib
import io
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from pre_processing.preprocess import FEATURE_COLUMNS, clean_features

MAX_ROWS = 100000
PREVIEW_ROWS = 100
MLP_BATCH = 8192
MLP_CHECKPOINT_SHA256 = (
    "daabbf556e5a9b03aef4bfb58a018d4dafad626bcf6dbaa5d2af9d614981a548"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_upload(content: bytes) -> pd.DataFrame:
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
        frame = pd.read_csv(
            io.StringIO(text), dtype="string", na_filter=False,
            on_bad_lines="error", nrows=MAX_ROWS + 1,
        )
    except (ValueError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise ValueError(f"Cannot read CSV: {exc}") from exc
    if frame.empty:
        raise ValueError("The CSV has no traffic rows.")
    if len(frame) > MAX_ROWS:
        raise ValueError(
            f"The CSV exceeds the {MAX_ROWS:,}-row limit. Split it into smaller files."
        )
    return frame


def load_shared_features(frame: pd.DataFrame, bundle_path: Path):
    if not bundle_path.is_file():
        raise FileNotFoundError(
            "The shared detector preprocessor is not ready. The verified "
            "detector.joblib and matching preprocessor are required."
        )
    bundle = joblib.load(bundle_path)
    if not isinstance(bundle, dict) or bundle.get("version") != 1:
        raise ValueError("Incompatible detector artifact; retrain the model.")
    features = bundle["preprocessor"].transform(clean_features(frame))
    if list(features.columns) != bundle.get("feature_names"):
        raise ValueError("Model and preprocessing features do not match; retrain the model.")
    if list(features.columns) != FEATURE_COLUMNS:
        raise ValueError("The shared preprocessor feature order is incompatible.")
    values = features.to_numpy(dtype=np.float64)
    if values.shape[1] != 23 or not np.isfinite(values).all():
        raise ValueError("Prepared input must be a finite 23-feature matrix.")
    return bundle, features


def lightgbm_scores(bundle: dict, features: pd.DataFrame) -> np.ndarray:
    probabilities = bundle["model"].predict_proba(features)[:, 1]
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if not np.isfinite(probabilities).all():
        raise ValueError("LightGBM returned invalid predictions.")
    return probabilities


def mlp_scores(features: pd.DataFrame, checkpoint_path: Path) -> np.ndarray:
    """Load only the verified detection checkpoint and score on CPU."""
    import torch
    from torch import nn

    if checkpoint_path is None or not checkpoint_path.is_file():
        raise FileNotFoundError(f"MLP checkpoint not found: {checkpoint_path}")
    actual_hash = sha256_file(checkpoint_path)
    if actual_hash != MLP_CHECKPOINT_SHA256:
        raise ValueError(
            "The MLP checkpoint hash does not match the verified "
            "23-feature detection model. The surrogate and the incompatible "
            "49-input checkpoint are not accepted."
        )

    class DetectionMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(23, 128), nn.ReLU(),
                nn.Linear(128, 64), nn.ReLU(),
                nn.Linear(64, 1),
            )

        def forward(self, values):
            return self.net(values).squeeze(-1)

    # This fixed local checkpoint is trusted and its hash was checked above.
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False
    )
    saved_features = checkpoint.get("features")
    if saved_features is not None and list(saved_features) != FEATURE_COLUMNS:
        raise ValueError("MLP checkpoint feature order differs from the preprocessor.")
    model = DetectionMLP()
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    mu = torch.as_tensor(checkpoint["mu"], dtype=torch.float32)
    sd = torch.as_tensor(checkpoint["sd"], dtype=torch.float32)
    if mu.shape != (23,) or sd.shape != (23,):
        raise ValueError("MLP normalization must contain 23 values.")
    if not torch.isfinite(mu).all() or not torch.isfinite(sd).all() or (sd == 0).any():
        raise ValueError("MLP normalization contains invalid values.")

    values = features.to_numpy(dtype=np.float32)
    outputs = []
    with torch.no_grad():
        for start in range(0, len(values), MLP_BATCH):
            batch = torch.from_numpy(values[start:start + MLP_BATCH])
            logits = model((batch - mu) / sd)
            outputs.append(torch.sigmoid(logits).numpy())
    probabilities = np.concatenate(outputs).astype(np.float64)
    if not np.isfinite(probabilities).all():
        raise ValueError("MLP returned invalid predictions.")
    return probabilities


def predict_csv(
    content: bytes,
    bundle_path: Path,
    model: str = "lightgbm",
    mlp_checkpoint_path: Path | None = None,
) -> dict:
    """Return server-side totals and at most 100 preview rows.

    LightGBM remains the default for compatibility with existing callers.
    MLP uses the same verified shared preprocessor but a separate frozen model.
    Uploaded traffic produces predictions, not accuracy or other labelled metrics.
    """
    if model not in {"lightgbm", "mlp"}:
        raise ValueError("Model must be 'lightgbm' or 'mlp'.")
    frame = read_upload(content)
    bundle, features = load_shared_features(frame, bundle_path)
    if model == "lightgbm":
        probabilities = lightgbm_scores(bundle, features)
        detector_name = "LightGBM"
    else:
        probabilities = mlp_scores(features, mlp_checkpoint_path)
        detector_name = "MLP"
    if len(probabilities) != len(frame):
        raise ValueError("Model returned the wrong number of predictions.")

    rows = []
    identifiers = [
        name for name in ("ts", "src_ip", "src_port", "dst_ip", "dst_port", "proto")
        if name in frame
    ]
    preview = frame[identifiers].iloc[:PREVIEW_ROWS]
    for index, (values, score) in enumerate(zip(
        preview.itertuples(index=False, name=None),
        probabilities[:PREVIEW_ROWS],
    )):
        row = dict(zip(identifiers, map(str, values)))
        row.update(
            row=index + 1,
            prediction="Attack" if score >= 0.5 else "Normal",
            attack_probability=float(score),
        )
        rows.append(row)
    attacks = int((probabilities >= 0.5).sum())
    return {
        "total": len(frame),
        "attacks": attacks,
        "normal": len(frame) - attacks,
        "threshold": 0.5,
        "model": model,
        "detector_name": detector_name,
        "columns": identifiers,
        "rows": rows,
        "preview_count": len(rows),
        "evaluation_note": (
            "These are predictions on uploaded traffic, not accuracy metrics. "
            "No ground-truth labels were used."
        ),
    }