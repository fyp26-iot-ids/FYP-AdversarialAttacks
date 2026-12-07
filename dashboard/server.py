"""Local-only dashboard server for ToN_IoT evaluation and verified PGD results.

Training is deliberately locked. Saved PGD experiments are read-only. The
verified pipeline can still be run separately from the project command line.
"""
from email import policy
from email.parser import BytesParser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse
import hashlib
import json
import os
import sys
import threading
import traceback

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
DASHBOARD = ROOT / "dashboard"
BUNDLE = ROOT / "model_results" / "Raw_DATASET" / "detector.joblib"
MLP_CHECKPOINT = Path(os.environ.get(
    "GUARDBREAKER_MLP_CHECKPOINT",
    str(
        ROOT.parent / "FYP-AdversarialAttacks" / "falsification_luqman"
        / "results" / "mlp_final.pt"
    ),
))
EXPERIMENT_REPORT = ROOT / "dashboard_experiments" / "independent_verification.json"
MAX_UPLOAD = 64 * 1024 * 1024
MAX_COMPARE_UPLOAD = 2 * MAX_UPLOAD + 1024 * 1024
BIND_ADDRESS = os.environ.get("DASHBOARD_BIND", "127.0.0.1")
PORT = int(os.environ.get("PORT", "8765"))
ALLOW_REMOTE = os.environ.get("DASHBOARD_ALLOW_REMOTE") == "1"
DIRECT = [
    "src_port", "dst_port", "duration",
    "src_bytes", "src_pkts", "src_ip_bytes",
]
lock = threading.Lock()
state = {"running": False, "exit_code": None, "log": ""}


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def experiment_definitions():
    definitions = {}
    for experiment in ("shared_1000", "mixed_100k"):
        epsilons = (0.50,) if experiment == "shared_1000" else (0.10, 0.25, 0.50)
        for target in ("lightgbm", "mlp"):
            for epsilon in epsilons:
                key = f"{experiment}:{target}:{epsilon:.2f}"
                prefix = f"{target}_eps_{epsilon:.2f}".replace(".", "p")
                folder = ROOT / "dashboard_experiments" / experiment / target
                definitions[key] = {
                    "key": key,
                    "experiment": experiment,
                    "target": target,
                    "epsilon": epsilon,
                    "scores": folder / f"{prefix}_scores.csv",
                    "result": folder / f"{prefix}_results.json",
                    "steps": folder / f"{prefix}_steps.csv",
                    "changes": folder / f"{prefix}_raw_changes.csv",
                }
    return definitions


def verified_experiments():
    """Return only entries covered by the successful independent verification."""
    if not EXPERIMENT_REPORT.is_file():
        return {}
    try:
        report = json.loads(EXPERIMENT_REPORT.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError("The independent experiment report cannot be read.") from exc
    if report.get("status") != "passed":
        raise ValueError("The independent experiment report has not passed.")
    definitions = experiment_definitions()
    entries = {}
    for item in report.get("experiments", []):
        key = (
            f"{item.get('experiment')}:{item.get('target')}:"
            f"{float(item.get('epsilon')):.2f}"
        )
        if key not in definitions:
            raise ValueError(f"Unknown experiment in verification report: {key}")
        if key in entries:
            raise ValueError(f"Duplicate experiment in verification report: {key}")
        if item.get("verification", {}).get("final_metrics_recomputed") != "passed":
            raise ValueError(f"Experiment is not independently verified: {key}")
        entries[key] = item
    if set(entries) != set(definitions):
        missing = sorted(set(definitions) - set(entries))
        raise ValueError(f"Verified experiment entries are missing: {missing}")
    return entries


def catalog_entry(item):
    attack = item["attack_results"]
    before = item.get("mixed_metrics_before")
    after = item.get("mixed_metrics_after")
    return {
        "key": f"{item['experiment']}:{item['target']}:{item['epsilon']:.2f}",
        "experiment": item["experiment"],
        "target": item["target"],
        "epsilon": item["epsilon"],
        "scope": item["scope"],
        "rows": item["rows"],
        "normal_rows": item["normal_rows"],
        "attack_rows": item["attack_rows"],
        "candidate_attacks": attack["candidate_attacks"],
        "evasions": attack["evasions"],
        "candidates_still_detected": attack["candidates_still_detected"],
        "candidate_evasion_rate": attack["candidate_evasion_rate"],
        "attack_recall_before_all_attacks": attack["attack_recall_before_all_attacks"],
        "attack_recall_after_all_attacks": attack["attack_recall_after_all_attacks"],
        "accuracy_before": before["accuracy"] if before else None,
        "accuracy_after": after["accuracy"] if after else None,
        "balanced_accuracy_before": before["balanced_accuracy"] if before else None,
        "balanced_accuracy_after": after["balanced_accuracy"] if after else None,
        "constraint_violations": item["reported_constraint_violations"],
        "roundtrip_tolerance_violations": item["roundtrip_tolerance_violations"],
    }


def checked_path(item, definition, name):
    relative = item.get("files", {}).get(name)
    if not relative:
        raise ValueError(f"The verification report does not identify the {name} file.")
    path = (ROOT / relative).resolve()
    try:
        path.relative_to(ROOT.resolve())
    except ValueError as exc:
        raise ValueError("An experiment file points outside the project.") from exc
    if path != definition[name].resolve():
        raise ValueError(f"Unexpected {name} path for {definition['key']}.")
    if not path.is_file():
        raise FileNotFoundError(f"Experiment file not found: {path}")
    return path


def downsample_curve(x_values, y_values, maximum=180):
    import numpy as np

    x_values = np.asarray(x_values, dtype=np.float64)
    y_values = np.asarray(y_values, dtype=np.float64)
    if len(x_values) > maximum:
        indices = np.unique(np.linspace(0, len(x_values) - 1, maximum).astype(int))
        x_values = x_values[indices]
        y_values = y_values[indices]
    return [
        {"x": float(x), "y": float(y)}
        for x, y in zip(x_values, y_values)
        if np.isfinite(x) and np.isfinite(y)
    ]


def score_distributions(scores):
    import numpy as np

    edges = np.linspace(0.0, 1.0, 21)
    candidate = scores["attack_candidate"].to_numpy(dtype=bool)
    original = scores["original_score"].to_numpy(dtype=np.float64)
    adversarial = scores["adversarial_score"].to_numpy(dtype=np.float64)
    series = {}
    for name, values, mask in (
        ("original_all", original, np.ones(len(scores), dtype=bool)),
        ("adversarial_all", adversarial, np.ones(len(scores), dtype=bool)),
        ("original_candidates", original, candidate),
        ("adversarial_candidates", adversarial, candidate),
    ):
        series[name] = np.histogram(values[mask], bins=edges)[0].astype(int).tolist()
    return {
        "bins": [
            {"left": float(edges[index]), "right": float(edges[index + 1])}
            for index in range(len(edges) - 1)
        ],
        "series": series,
        "note": "Candidate distributions contain only attacks detected before PGD.",
    }


def mixed_curves(scores):
    import numpy as np
    from sklearn.metrics import precision_recall_curve, roc_curve

    labels = scores["label"].to_numpy(dtype=np.int8)
    if len(np.unique(labels)) != 2:
        return {
            "available": False,
            "reason": "ROC and PR curves require both normal and attack rows.",
        }
    output = {"available": True, "reason": None}
    for name, column in (
        ("before", "original_score"), ("after", "adversarial_score")
    ):
        values = scores[column].to_numpy(dtype=np.float64)
        false_positive, true_positive, _ = roc_curve(labels, values)
        precision, recall, _ = precision_recall_curve(labels, values)
        output[name] = {
            "roc": downsample_curve(false_positive, true_positive),
            "pr": downsample_curve(recall, precision),
        }
    return output


def preview_rows(scores, changes):
    import pandas as pd

    candidate = scores["attack_candidate"].to_numpy(dtype=bool)
    candidate_scores = scores.loc[candidate]
    evasions = candidate_scores.loc[
        candidate_scores["evasion_success"] == 1
    ].head(5).index.tolist()
    detected = candidate_scores.loc[
        candidate_scores["evasion_success"] == 0
    ].head(5).index.tolist()
    selected = []
    for index in evasions + detected + candidate_scores.index.tolist():
        if index not in selected:
            selected.append(index)
        if len(selected) == 10:
            break

    changes = changes.copy()
    changes["sample_id"] = changes["sample_id"].astype(str)
    changes = changes.set_index("sample_id", drop=False)
    rows = []
    for index in selected:
        score_row = scores.loc[index]
        sample_id = str(score_row["sample_id"])
        change_row = changes.loc[sample_id]
        features = {}
        for column in DIRECT:
            features[column] = {
                "original": float(change_row[f"{column}_original"]),
                "adversarial": float(change_row[f"{column}_adversarial"]),
            }
        rows.append({
            "sample_id": sample_id,
            "type": str(score_row["type"]),
            "original_score": float(score_row["original_score"]),
            "adversarial_score": float(score_row["adversarial_score"]),
            "original_prediction": int(score_row["original_prediction"]),
            "adversarial_prediction": int(score_row["adversarial_prediction"]),
            "outcome": "Evasion" if int(score_row["evasion_success"]) else "Still detected",
            "features": features,
        })
    return {
        "rows": rows,
        "note": (
            "Up to five evasions and five still-detected candidates, in saved row "
            "order. These are attack candidates, not a general traffic preview."
        ),
    }


def experiment_detail(key):
    import pandas as pd

    entries = verified_experiments()
    if key not in entries:
        raise FileNotFoundError("No verified saved result exists for this selection.")
    item = entries[key]
    definition = experiment_definitions()[key]
    paths = {
        name: checked_path(item, definition, name)
        for name in ("scores", "result", "steps", "changes")
    }
    if sha256_file(paths["scores"]) != item["scores_sha256"]:
        raise ValueError(
            "The scores CSV has changed since independent verification. "
            "Run verification again before using it in the dashboard."
        )
    saved = json.loads(paths["result"].read_text(encoding="utf-8"))
    if saved.get("target_detector") != definition["target"]:
        raise ValueError("The result JSON target does not match the selection.")
    if not math_isclose(
        saved.get("config", {}).get("epsilon_shared_prepared_units"),
        definition["epsilon"],
    ):
        raise ValueError("The result JSON epsilon does not match the selection.")

    scores = pd.read_csv(
        paths["scores"], dtype={"sample_id": str, "type": str},
        keep_default_na=False,
    )
    steps_frame = pd.read_csv(paths["steps"])
    changes = pd.read_csv(
        paths["changes"], dtype={"sample_id": str, "type": str},
        keep_default_na=False,
    )
    if len(scores) != item["rows"]:
        raise ValueError("The scores CSV row count does not match verification.")
    if len(steps_frame) != 21:
        raise ValueError("The saved step history must contain steps 0 through 20.")

    return {
        "key": key,
        "experiment": item["experiment"],
        "target": item["target"],
        "epsilon": item["epsilon"],
        "scope": item["scope"],
        "rows": item["rows"],
        "normal_rows": item["normal_rows"],
        "attack_rows": item["attack_rows"],
        "gradient_guide": saved.get("gradient_guide"),
        "config": saved.get("config"),
        "attack_results": item["attack_results"],
        "mixed_metrics_before": item.get("mixed_metrics_before"),
        "mixed_metrics_after": item.get("mixed_metrics_after"),
        "per_attack_type": item.get("per_attack_type"),
        "feature_changes": item.get("feature_changes"),
        "score_distributions": score_distributions(scores),
        "curves": mixed_curves(scores),
        "steps": steps_frame.to_dict(orient="records"),
        "steps_note": (
            "Steps 0-20 are the saved internal PGD history. Final metrics come "
            "from the reconstructed and reprocessed raw CSV and can differ slightly."
        ),
        "preview": preview_rows(scores, changes),
        "constraint_violations": item["reported_constraint_violations"],
        "roundtrip_tolerance_violations": item["roundtrip_tolerance_violations"],
        "raw_file_verification": saved.get("raw_file_verification"),
        "limitations": saved.get("limitations", []),
        "verification": item.get("verification"),
        "scores_sha256": item["scores_sha256"],
        "original_input_sha256": item["original_input_sha256"],
    }


def math_isclose(actual, expected):
    try:
        return abs(float(actual) - float(expected)) <= 1e-12
    except (TypeError, ValueError):
        return False


class Handler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        if not ALLOW_REMOTE:
            self.send_header("X-Frame-Options", "DENY")
        super().end_headers()

    def respond(self, status, value):
        body = json.dumps(value, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def valid_host(self):
        host = self.headers.get("Host", "")
        if ALLOW_REMOTE:
            return bool(host) and not any(value in host for value in ("/", "\\", " ", "@"))
        valid_names = {
            f"127.0.0.1:{self.server.server_port}",
            f"localhost:{self.server.server_port}",
        }
        return host in valid_names

    def valid_origin(self):
        origin = self.headers.get("Origin")
        if ALLOW_REMOTE:
            scheme = self.headers.get("X-Forwarded-Proto", "http").split(",")[0]
            return origin in {
                f"{scheme}://{self.headers.get('Host', '')}",
                f"http://{self.headers.get('Host', '')}",
                f"https://{self.headers.get('Host', '')}",
            }
        valid_origins = {
            f"http://127.0.0.1:{self.server.server_port}",
            f"http://localhost:{self.server.server_port}",
        }
        return origin in valid_origins

    def experiment_get(self, path, query):
        try:
            if path == "/api/experiments":
                entries = verified_experiments()
                values = [catalog_entry(item) for item in entries.values()]
                values.sort(key=lambda item: (
                    item["experiment"], item["target"], item["epsilon"]
                ))
                return self.respond(200, {
                    "ready": True,
                    "count": len(values),
                    "experiments": values,
                    "note": (
                        "Only independently verified saved results are listed. "
                        "Selecting an experiment never starts PGD."
                    ),
                })
            entries = verified_experiments()
            experiment = parse_qs(query).get("experiment", [""])[0]
            target = parse_qs(query).get("target", [""])[0]
            epsilon_text = parse_qs(query).get("epsilon", [""])[0]
            try:
                epsilon = float(epsilon_text)
            except ValueError as exc:
                raise ValueError("A valid precomputed epsilon is required.") from exc
            key = f"{experiment}:{target}:{epsilon:.2f}"
            if key not in entries:
                return self.respond(404, {
                    "error": "No verified saved result exists for this selection."
                })
            return self.respond(200, experiment_detail(key))
        except (ValueError, FileNotFoundError) as exc:
            return self.respond(400, {"error": str(exc)})
        except Exception:
            traceback.print_exc()
            return self.respond(500, {
                "error": "Could not load the saved experiment. Check the local server output."
            })

    def do_GET(self):
        if not self.valid_host():
            return self.respond(403, {"error": "Invalid host"})
        parsed = urlparse(self.path)
        if parsed.path in ("/api/experiments", "/api/experiment"):
            return self.experiment_get(parsed.path, parsed.query)
        if parsed.path == "/api/status":
            with lock:
                result = dict(state)
            result["detector_ready"] = BUNDLE.is_file()
            result["detectors"] = {
                "lightgbm": BUNDLE.is_file(),
                "mlp": BUNDLE.is_file() and MLP_CHECKPOINT.is_file(),
            }
            result["training_ready"] = False
            result["training_message"] = (
                "Training is locked in the ToN_IoT presentation dashboard."
            )
            result["experiment_report_ready"] = EXPERIMENT_REPORT.is_file()
            return self.respond(200, result)
        return super().do_GET()

    def content_length(self, maximum):
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise ValueError("Invalid upload length") from exc
        if length <= 0 or length > maximum:
            raise ValueError("The upload is empty or exceeds the allowed size.")
        return length

    def do_POST(self):
        path = urlparse(self.path).path
        if path not in ("/api/run", "/api/detect", "/api/compare"):
            return self.respond(404, {"error": "Not found"})
        if not self.valid_host() or not self.valid_origin():
            return self.respond(
                403,
                {"error": "Requests must come from the local dashboard"},
            )
        if path == "/api/run":
            return self.respond(403, {
                "error": (
                    "Training is locked in this ToN_IoT presentation build. "
                    "Use the verified detector or run the training pipeline "
                    "separately after validating its dataset path."
                )
            })
        try:
            if path == "/api/detect":
                length = self.content_length(MAX_UPLOAD)
                model = parse_qs(urlparse(self.path).query).get(
                    "model", ["lightgbm"]
                )[0]
                if model not in {"lightgbm", "mlp"}:
                    raise ValueError("Model must be 'lightgbm' or 'mlp'.")
                from Model.detect import predict_csv
                result = predict_csv(
                    self.rfile.read(length), BUNDLE, model=model,
                    mlp_checkpoint_path=MLP_CHECKPOINT,
                )
                return self.respond(200, result)

            model = parse_qs(urlparse(self.path).query).get(
                "model", ["lightgbm"]
            )[0]
            if model not in {"lightgbm", "mlp"}:
                raise ValueError("Model must be 'lightgbm' or 'mlp'.")
            length = self.content_length(MAX_COMPARE_UPLOAD)
            content_type = self.headers.get("Content-Type", "")
            if not content_type.lower().startswith("multipart/form-data"):
                return self.respond(400, {"error": "A matched CSV pair is required."})
            body = self.rfile.read(length)
            message = BytesParser(policy=policy.default).parsebytes(
                f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8")
                + body
            )
            if not message.is_multipart():
                return self.respond(400, {"error": "Invalid multipart upload."})
            uploads = {}
            for part in message.iter_parts():
                if part.get_content_disposition() != "form-data":
                    continue
                name = part.get_param("name", header="content-disposition")
                if name not in ("original", "adversarial"):
                    continue
                payload = part.get_payload(decode=True) or b""
                if not payload or len(payload) > MAX_UPLOAD:
                    return self.respond(400, {
                        "error": f"The {name} CSV is empty or exceeds 64 MiB."
                    })
                uploads[name] = payload
            if set(uploads) != {"original", "adversarial"}:
                return self.respond(400, {
                    "error": "Select both original and adversarial CSV files."
                })
            from Model.comparison import compare_csv
            result = compare_csv(
                uploads["original"],
                uploads["adversarial"],
                BUNDLE,
                model=model,
                mlp_checkpoint_path=MLP_CHECKPOINT,
            )
            return self.respond(200, result)
        except (ValueError, FileNotFoundError) as exc:
            return self.respond(400, {"error": str(exc)})
        except Exception:
            traceback.print_exc()
            return self.respond(500, {
                "error": "Evaluation failed. Check the local server output."
            })


if __name__ == "__main__":
    server = ThreadingHTTPServer(
        (BIND_ADDRESS, PORT),
        partial(Handler, directory=str(DASHBOARD)),
    )
    print(f"Dashboard available at http://{BIND_ADDRESS}:{PORT}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()