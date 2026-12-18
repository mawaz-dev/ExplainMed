"""Exercise the same end-to-end checks used for Docker deployment."""
from http.server import ThreadingHTTPServer
from threading import Thread
import unittest
from explainmed.dashboard import ResearchSession, handler_for
from scripts.dashboard_smoke import smoke


class DeploymentSmokeTests(unittest.TestCase):
    def test_smoke_and_health(self):
        with ThreadingHTTPServer(("127.0.0.1", 0), handler_for(ResearchSession("data/example"))) as server:
            worker = Thread(target=server.serve_forever)
            worker.start()
            try:
                self.assertEqual(smoke(server.server_port, health_only=True),
                                 {"healthy": True, "synthetic_only": True})
                result = smoke(server.server_port)
                self.assertEqual(result["checks"], "passed")
                self.assertEqual(result["held_out_records"], 30)
            finally:
                server.shutdown()
                worker.join()
