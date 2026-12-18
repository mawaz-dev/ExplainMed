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

    def test_request_validation(self):
        for path in ("/api/summary?x=1", "/%2e%2e/records.csv", "http://[invalid", "/" + "x" * 170):
            with self.subTest(path=path):
                self.assertEqual(self.request(path, {"Host": f"127.0.0.1:{self.server.server_port}"})[0], 400)
        trained = next(i for i in range(1, 121)
                       if f"SYN-{i:06d}" not in self.session.records)
        self.assertEqual(self.request(f"/api/record/SYN-{trained:06d}")[0], 404)
