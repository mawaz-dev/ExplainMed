"""Check the running fictional research dashboard via its public HTTP contract."""
import argparse
from http.client import HTTPConnection
import json
import math
import time


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def request(port, path, host=None):
    connection = HTTPConnection("127.0.0.1", port, timeout=3)
    try:
        connection.request("GET", path, headers={} if host is None else {"Host": host})
        response = connection.getresponse()
        return response.status, response.read(), dict(response.getheaders())
    finally:
        connection.close()


def smoke(port=8765, *, health_only=False):
    status, body, headers = request(port, "/api/summary")
    require(status == 200 and "application/json" in headers["Content-Type"], "summary unavailable")
    report = json.loads(body)
    require(report["synthetic_only"] is True and report["test_rows"] > 0, "synthetic data required")
    require(len(report["record_ids"]) == report["test_rows"], "held-out inventory mismatch")
    if health_only:
        return {"healthy": True, "synthetic_only": True}
    require(headers["Cache-Control"] == "no-store", "unexpected cache policy")
    for path, marker in (("/", b"Fictional"), ("/app.js", b"fetch"), ("/style.css", b"body")):
        status, body, _ = request(port, path)
        require(status == 200 and marker in body, f"asset unavailable: {path}")
    status, body, _ = request(port, "/api/record/" + report["record_ids"][0])
    explanation = json.loads(body)
    require(status == 200 and math.isclose(explanation["model_score"], explanation["reconstructed_score"], abs_tol=1e-12),
            "explanation fidelity failed")
    require(request(port, "/api/record/SYN-999999")[0] == 404, "unknown record accepted")
    require(request(port, "/api/summary", host="example.invalid")[0] == 403, "invalid Host accepted")
    require(request(port, "/api/summary?x=1")[0] == 400, "invalid query accepted")
    return {"healthy": True, "synthetic_only": True, "held_out_records": report["test_rows"], "checks": "passed"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--health-only", action="store_true")
    parser.add_argument("--wait-seconds", type=int, default=0)
    args = parser.parse_args()
    deadline = time.monotonic() + args.wait_seconds
    while True:
        try:
            print(json.dumps(smoke(args.port, health_only=args.health_only)))
            return
        except OSError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.5)


if __name__ == "__main__":
    main()
