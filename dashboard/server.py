"""Local-only dashboard server; training stays on the machine running it."""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import json
import subprocess
import sys
import threading

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
DASHBOARD = ROOT / "dashboard"
REPORT = ROOT / "model_results" / "Raw_DATASET" / "metrics.json"
DATASET = ROOT / "Raw_DATASET"
BUNDLE = ROOT / "model_results" / "Raw_DATASET" / "detector.joblib"
MAX_UPLOAD = 20 * 1024 * 1024
lock = threading.Lock()
state = {"running": False, "exit_code": None, "log": ""}


def execute_pipeline():
    try:
        process = subprocess.Popen([sys.executable, "-u", str(ROOT / "main.py")], cwd=ROOT,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, encoding="utf-8", errors="replace")
        for line in process.stdout:
            with lock:
                state["log"] = (state["log"] + line)[-30000:]
        code = process.wait()
    except Exception as exc:
        with lock:
            state["log"] += f"\nCould not start pipeline: {exc}\n"
        code = -1
    with lock:
        state.update(running=False, exit_code=code)


class Handler(SimpleHTTPRequestHandler):
    def respond(self, status, value):
        body = json.dumps(value).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def valid_host(self):
        return self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}"

    def do_GET(self):
        if not self.valid_host():
            return self.respond(403, {"error": "Invalid host"})
        if self.path == "/api/status":
            with lock:
                result = dict(state)
            result["detector_ready"] = BUNDLE.is_file()
            try:
                result["report"] = json.loads(REPORT.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                result["report"] = None
            return self.respond(200, result)
        return super().do_GET()

    def do_POST(self):
        if self.path not in ("/api/run", "/api/detect"):
            return self.respond(404, {"error": "Not found"})
        expected = f"http://127.0.0.1:{self.server.server_port}"
        if not self.valid_host() or self.headers.get("Origin") != expected:
            return self.respond(403, {"error": "Requests must come from the local dashboard"})
        if self.path == "/api/detect":
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                return self.respond(400, {"error": "Invalid upload length"})
            if length <= 0 or length > MAX_UPLOAD:
                return self.respond(400, {"error": "Select a CSV file no larger than 20 MiB."})
            try:
                from Model.detect import predict_csv
                return self.respond(200, predict_csv(self.rfile.read(length), BUNDLE))
            except (ValueError, FileNotFoundError) as exc:
                return self.respond(400, {"error": str(exc)})
            except Exception:
                return self.respond(500, {"error": "Detection failed. Check the local server output."})
        if not any(DATASET.glob("*.csv")):
            return self.respond(400, {"error": "No CSV files found in Raw_DATASET/"})
        with lock:
            if state["running"]:
                return self.respond(409, {"error": "Pipeline is already running"})
            state.update(running=True, exit_code=None, log="Starting pipeline...\n")
        threading.Thread(target=execute_pipeline, daemon=True).start()
        return self.respond(202, {"started": True})


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", 8765), partial(Handler, directory=str(DASHBOARD)))
    print("Dashboard available at http://127.0.0.1:8765", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
