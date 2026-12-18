"""Read-only loopback research dashboard for verified fictional datasets."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re

from explainmed.calibration import THRESHOLDS, threshold_metrics, reliability
from explainmed.dataset import generate, verify_dataset
from explainmed.explanation import explain_record
from explainmed.model import fit_baseline

ASSETS = Path(__file__).with_name("web")
STATIC = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
          "/style.css": ("style.css", "text/css")}


class ResearchSession:
    def __init__(self, dataset, seed=2026):
        verified = verify_dataset(dataset)
        records = generate(verified["seed"], verified["summary"]["rows"])
        self.model, report, self.predictions = fit_baseline(records, verified["sha256"], seed=seed)
        held_out = set(report["test_ids"])
        self.records = {r.record_id: r for r in records if r.record_id in held_out}
        self.summary = {k: report[k] for k in ("synthetic_only", "dataset_sha256", "split_seed",
                        "train_rows", "test_rows", "logistic", "prevalence_baseline")}
        self.summary["record_ids"] = list(self.records)
        labels = [row["review_flag"] for row in self.predictions]
        scores = [row["score"] for row in self.predictions]
        self.summary["thresholds"] = [threshold_metrics(labels, scores, t) for t in THRESHOLDS]
        self.summary["reliability"] = reliability(labels, scores)

    def explanation(self, record_id):
        if record_id not in self.records:
            raise ValueError("Unknown held-out fictional record")
        return explain_record(self.model, self.records[record_id])


def handler_for(session):
    class Handler(BaseHTTPRequestHandler):
        def respond(self, status, data, content_type):
            self.send_response(status)
            self.send_header("Content-Type", content_type + "; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'")
            self.end_headers()
            self.wfile.write(data)

        def json_response(self, status, value):
            self.respond(status, json.dumps(value, allow_nan=False).encode(), "application/json")

        def do_GET(self):
            port = self.server.server_port
            if self.headers.get_all("Host") not in ([f"127.0.0.1:{port}"], [f"localhost:{port}"]):
                return self.json_response(403, {"error": "Loopback Host required"})
            target = self.path
            if (len(target) > 160 or not target.startswith("/") or target.startswith("//")
                    or not re.fullmatch(r"/[A-Za-z0-9/._-]*", target)):
                return self.json_response(400, {"error": "Invalid request target"})
            if target in STATIC:
                filename, mime = STATIC[target]
                return self.respond(200, (ASSETS / filename).read_bytes(), mime)
            if target == "/api/summary":
                return self.json_response(200, session.summary)
            match = re.fullmatch(r"/api/record/(SYN-[0-9]{6})", target)
            if match:
                try:
                    return self.json_response(200, session.explanation(match.group(1)))
                except ValueError:
                    return self.json_response(404, {"error": "Unknown held-out record"})
            return self.json_response(404, {"error": "Not found"})
    return Handler


def serve(dataset, port=8765, seed=2026):
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("Port must be in [1, 65535]")
    session = ResearchSession(dataset, seed)
    with ThreadingHTTPServer(("127.0.0.1", port), handler_for(session)) as server:
        print(f"Fictional research dashboard: http://127.0.0.1:{port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
