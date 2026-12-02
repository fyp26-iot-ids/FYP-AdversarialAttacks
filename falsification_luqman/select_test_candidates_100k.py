import joblib
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "data_split" / "Raw_DATASET"
RESULTS = ROOT / "falsification_luqman" / "results" / "Raw_DATASET"
CHECKPOINT = RESULTS.parent / "mlp_final.pt"
OUTPUT_DIR = RESULTS / "attack_100k"
OUTPUT = OUTPUT_DIR / "test_candidates_100k.npz"
OUTPUT_CSV = OUTPUT_DIR / "test_true_positive_original.csv"

SEED = 42
CHUNK_SIZE = 100_000
SAMPLE_SIZE = int(__import__("os").environ.get("PGD_SAMPLE_SIZE", "100000"))
if SAMPLE_SIZE < 1:
    raise ValueError("Sample size must be positive")
LIGHTGBM_PATH = ROOT / "model_results" / "Raw_DATASET" / "lightgbm_model.joblib"
lightgbm = joblib.load(LIGHTGBM_PATH)


class MLP(nn.Module):
    def __init__(self, n_in):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


checkpoint = torch.load(
    CHECKPOINT,
    map_location="cpu",
    weights_only=False,
)

preprocessor_artifact = joblib.load(RESULTS / "attack_preprocessor.joblib")
features = checkpoint.get("features") or preprocessor_artifact["feature_columns"]
model = MLP(len(features))
model.load_state_dict(checkpoint["state_dict"])
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
print(f"Surrogate device: {device}", flush=True)
model.eval()

mu = torch.as_tensor(checkpoint["mu"], dtype=torch.float32, device=device)
sd = torch.as_tensor(checkpoint["sd"], dtype=torch.float32, device=device)


@torch.no_grad()
def predict_scores(x):
    outputs = []

    for start in range(0, len(x), 8192):
        values = torch.from_numpy(x[start:start + 8192]).to(device)
        normalized = (values - mu) / sd
        logits = model(normalized)
        outputs.append(torch.sigmoid(logits).cpu().numpy())

    return np.concatenate(outputs)


rng = np.random.default_rng(SEED)

selected_x = np.empty((0, len(features)), dtype=np.float32)
selected_type = np.empty(0, dtype="<U32")
selected_time = np.empty(0, dtype=np.float64)
selected_source = np.empty(0, dtype="<U32")
selected_row = np.empty(0, dtype=np.int64)
selected_score = np.empty(0, dtype=np.float32)
selected_priority = np.empty(0, dtype=np.float64)

seen_attacks = Counter()
detected_attacks = Counter()

total_rows = 0
total_attacks = 0
total_detected = 0

read_columns = features + ["label", "type", "__time"]
files = sorted((DATASET_DIR / "test").glob("*.csv"))

if not files:
    raise FileNotFoundError("No test CSV files were found.")

print("Scanning test data for correctly detected attacks...")
print(f"Random sample target: {SAMPLE_SIZE:,}")
print(f"Random seed: {SEED}")

for path in files:
    print(f"Reading {path.name}", flush=True)
    offset = 0

    with pd.read_csv(
        path,
        usecols=read_columns,
        chunksize=CHUNK_SIZE,
    ) as reader:
        for chunk in reader:
            x = chunk[features].to_numpy(dtype=np.float32)
            y = chunk["label"].to_numpy(dtype=np.int8)
            types = chunk["type"].astype(str).to_numpy()
            times = chunk["__time"].to_numpy(dtype=np.float64)

            if not np.isfinite(x).all():
                raise ValueError(f"Nonfinite model input in {path.name}")

            scores = predict_scores(x)
            # Score the same float32 representation that is saved for the attack.
            lightgbm_scores = lightgbm.predict_proba(pd.DataFrame(x, columns=features))[:, 1]
            predictions = (lightgbm_scores >= 0.5).astype(np.int8)

            attack_indices = np.flatnonzero(y == 1)
            detected_indices = np.flatnonzero(
                (y == 1) & (predictions == 1)
            )

            total_rows += len(chunk)
            total_attacks += len(attack_indices)
            total_detected += len(detected_indices)

            seen_attacks.update(types[attack_indices].tolist())
            detected_attacks.update(types[detected_indices].tolist())

            if len(detected_indices) == 0:
                offset += len(chunk)
                continue

            # Give every detected attack a random priority. Keeping the
            # smallest priorities gives a uniform sample from all detected rows.
            candidate_x = x[detected_indices].copy()
            candidate_type = types[detected_indices].copy()
            candidate_time = times[detected_indices].copy()
            candidate_source = np.full(len(detected_indices), path.name)
            candidate_row = offset + detected_indices
            candidate_score = scores[detected_indices].copy()
            candidate_priority = rng.random(len(detected_indices))

            selected_x = np.concatenate((selected_x, candidate_x), axis=0)
            selected_type = np.concatenate((selected_type, candidate_type))
            selected_time = np.concatenate((selected_time, candidate_time))
            selected_source = np.concatenate((selected_source, candidate_source))
            selected_row = np.concatenate((selected_row, candidate_row))
            selected_score = np.concatenate((selected_score, candidate_score))
            selected_priority = np.concatenate(
                (selected_priority, candidate_priority)
            )

            if len(selected_priority) > SAMPLE_SIZE:
                keep = np.argpartition(
                    selected_priority,
                    SAMPLE_SIZE - 1,
                )[:SAMPLE_SIZE]

                selected_x = selected_x[keep]
                selected_type = selected_type[keep]
                selected_time = selected_time[keep]
                selected_source = selected_source[keep]
                selected_row = selected_row[keep]
                selected_score = selected_score[keep]
                selected_priority = selected_priority[keep]

            offset += len(chunk)

if total_detected < SAMPLE_SIZE:
    raise RuntimeError(
        f"Only {total_detected:,} detected attacks are available; "
        f"cannot select {SAMPLE_SIZE:,}."
    )

if len(selected_x) != SAMPLE_SIZE:
    raise RuntimeError(
        f"Unexpected selected sample size: {len(selected_x):,}"
    )

# Put the final random sample in a stable order.
order = np.argsort(selected_priority)
selected_x = selected_x[order]
selected_type = selected_type[order]
selected_time = selected_time[order]
selected_source = selected_source[order]
selected_row = selected_row[order]
selected_score = selected_score[order]
selected_priority = selected_priority[order]

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

np.savez_compressed(
    OUTPUT,
    X=selected_x,
    y=np.ones(SAMPLE_SIZE, dtype=np.int8),
    type=selected_type,
    time=selected_time,
    source_file=selected_source,
    row_index=selected_row,
    original_score=selected_score,
    features=np.array(features),
    selection_priority=selected_priority,
)

metadata = pd.DataFrame({
    "sample_id": np.arange(SAMPLE_SIZE),
    "attack_type": selected_type,
    "flow_time": selected_time,
    "source_file": selected_source,
    "prepared_row_index": selected_row,
    "true_label": np.ones(SAMPLE_SIZE, dtype=np.int8),
    "mlp_original_score": selected_score,
})

model_inputs = pd.DataFrame(selected_x, columns=features)
output_frame = pd.concat((metadata, model_inputs), axis=1)
output_frame.to_csv(OUTPUT_CSV, index=False)

print("\nTest scan summary:")
print(f"Rows scanned: {total_rows:,}")
print(f"Attacks found: {total_attacks:,}")
print(f"Attacks detected: {total_detected:,}")
print(f"LightGBM test attack recall: {total_detected / total_attacks:.6f}" if total_attacks else "No attacks found")

selected_counts = Counter(selected_type.tolist())
print("\nSelected candidates by attack type:")
for attack_type in sorted(detected_attacks):
    print(
        f"{attack_type}: selected={selected_counts[attack_type]:,}, "
        f"detected_available={detected_attacks[attack_type]:,}, "
        f"total_attacks={seen_attacks[attack_type]:,}"
    )

print(f"\nTotal selected candidates: {len(selected_x):,}")
print(f"Saved candidate arrays to: {OUTPUT}")
print(f"Saved original CSV to: {OUTPUT_CSV}")
print(f"CSV rows and columns: {output_frame.shape}")
