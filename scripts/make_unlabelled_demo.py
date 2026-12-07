"""Create an unlabelled raw ToN_IoT CSV for the Analyze traffic section.

Run from the repository root. The source is read-only. The output never contains
label, true_label, or type, and an existing demo file is never overwritten.
"""
from hashlib import sha256
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = (
    ROOT / "dashboard_experiments" / "mixed_100k" / "original"
    / "mixed_original_100k.csv"
)
OUTPUT = (
    ROOT / "dashboard_experiments" / "demo_upload"
    / "ton_iot_unlabelled_100k.csv"
)
EVALUATION_METADATA = ["label", "true_label", "type"]
EXPECTED_ROWS = 100_000


def file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    if not SOURCE.is_file():
        raise FileNotFoundError(f"Original mixed sample not found: {SOURCE}")
    if OUTPUT.exists():
        raise FileExistsError(
            f"Demo already exists and was not overwritten: {OUTPUT}"
        )

    frame = pd.read_csv(SOURCE, dtype="string", keep_default_na=False)
    if len(frame) != EXPECTED_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_ROWS:,} source rows, found {len(frame):,}."
        )
    if "sample_id" not in frame.columns:
        raise ValueError("The source must contain sample_id.")
    if frame["sample_id"].eq("").any() or frame["sample_id"].duplicated().any():
        raise ValueError("The source sample_id values must be nonempty and unique.")

    removed = [name for name in EVALUATION_METADATA if name in frame.columns]
    if not removed:
        raise ValueError("The source has no label or type columns to remove.")

    demo = frame.drop(columns=EVALUATION_METADATA, errors="ignore")
    if any(name in demo.columns for name in EVALUATION_METADATA):
        raise RuntimeError("Evaluation metadata was not completely removed.")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("x", encoding="utf-8", newline="") as handle:
        demo.to_csv(handle, index=False)

    print(f"Rows written: {len(demo):,}")
    print(f"Removed evaluation columns: {', '.join(removed)}")
    print("Kept raw features and sample_id; no predictions or scores were added.")
    print(f"Output: {OUTPUT}")
    print(f"SHA256: {file_sha256(OUTPUT)}")
    print("Upload this file under Analyze traffic. Labels are not required there.")


if __name__ == "__main__":
    main()