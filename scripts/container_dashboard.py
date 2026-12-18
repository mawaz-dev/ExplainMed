"""Container-only entry point: publish this port to host loopback only."""
from http.server import ThreadingHTTPServer
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from explainmed.dashboard import ResearchSession, handler_for


def main():
    session = ResearchSession(ROOT / "data/example")
    # Normal CLI binds to 127.0.0.1. Docker needs an internal bridge listener;
    # the run command must publish 127.0.0.1:8765:8765, never a public port.
    with ThreadingHTTPServer(("0.0.0.0", 8765), handler_for(session)) as server:
        print("Synthetic-only dashboard on container port 8765", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
