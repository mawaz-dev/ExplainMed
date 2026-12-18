import unittest
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import json
from threading import Thread

from explainmed.dashboard import ResearchSession, handler_for


class DashboardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.session = ResearchSession("data/example")
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), handler_for(cls.session))
        cls.worker = Thread(target=cls.server.serve_forever, daemon=True)
        cls.worker.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.worker.join()

    def request(self, path, headers=None):
        connection = HTTPConnection("127.0.0.1", self.server.server_port, timeout=4)
        try:
            connection.request("GET", path, headers=headers or {})
            response = connection.getresponse()
            return response.status, response.read(), dict(response.getheaders())
        finally:
            connection.close()

    def test_summary_and_explanation(self):
        status, body, _ = self.request("/api/summary")
        self.assertEqual(status, 200)
        summary = json.loads(body)
        self.assertTrue(summary["synthetic_only"])
        self.assertEqual(len(summary["thresholds"]), 9)
        self.assertEqual(sum(b["count"] for b in summary["reliability"]["bins"]), summary["test_rows"])
        for row in summary["thresholds"]:
            self.assertEqual(sum(row[k] for k in ("tp", "fp", "tn", "fn")), summary["test_rows"])
        self.assertEqual(len(summary["record_ids"]), summary["test_rows"])
        status, body, _ = self.request("/api/record/" + summary["record_ids"][0])
        report = json.loads(body)
        self.assertEqual(status, 200)
        self.assertAlmostEqual(report["model_score"], report["reconstructed_score"], places=12)

    def test_assets_and_unknown_paths(self):
        status, body, headers = self.request("/")
        self.assertEqual(status, 200)
        self.assertIn(b"Fictional dimensionless signals", body)
        self.assertEqual(headers["Cache-Control"], "no-store")
        self.assertEqual(self.request("/../dataset.json")[0], 404)
        self.assertEqual(self.request("/api/record/SYN-999999")[0], 404)
        self.assertEqual(self.request("/", {"Host": "example.com"})[0], 403)
