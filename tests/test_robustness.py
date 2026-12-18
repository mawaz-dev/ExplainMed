"""Seeded property checks and adversarial input cases; no real records."""
import hashlib
import json
import math
from pathlib import Path
import random
import tempfile
import unittest

from explainmed.calibration import THRESHOLDS, reliability, threshold_metrics
from explainmed.dashboard import ResearchSession
from explainmed.dataset import encode, export_dataset, generate, verify_dataset
from explainmed.explanation import explain_record
from explainmed.model import fit_baseline, load_model
from explainmed.validation import strict_json


class RobustnessTests(unittest.TestCase):
    def test_seeded_model_properties(self):
        for seed in range(12):
            with self.subTest(seed=seed):
                records = generate(seed, 120)
                encoded = encode(records)
                self.assertEqual(encoded, encode(generate(seed, 120)))
                model, report, predictions = fit_baseline(records, hashlib.sha256(encoded).hexdigest(), seed=seed)
                self.assertFalse(set(report["train_ids"]) & set(report["test_ids"]))
                self.assertEqual(len(report["train_ids"]) + len(report["test_ids"]), len(records))
                lookup = {r.record_id: r for r in records}
                for row in predictions:
                    x = explain_record(model, lookup[row["record_id"]])
                    self.assertAlmostEqual(x["model_score"], row["score"], places=12)
                    self.assertAlmostEqual(x["model_logit"], x["reference_logit"] +
                                           math.fsum(t["logit_contribution"] for t in x["terms"]), places=12)

    def test_threshold_and_bin_invariants(self):
        rng = random.Random(23)
        for _ in range(40):
            pairs = [(rng.randrange(2), rng.choice([0.0, 1.0, rng.random()])) for _ in range(50)]
            labels, scores = zip(*pairs)
            previous = len(pairs)
            for threshold in THRESHOLDS:
                r = threshold_metrics(labels, scores, threshold)
                self.assertEqual(r["tp"] + r["fp"] + r["tn"] + r["fn"], len(pairs))
                self.assertLessEqual(r["tp"] + r["fp"], previous)
                previous = r["tp"] + r["fp"]
            report = reliability(labels, scores)
            self.assertEqual(sum(x["count"] for x in report["bins"]), len(pairs))
            self.assertTrue(0 <= report["ece"] <= 1)

    def test_strict_json(self):
        for value in ('{"seed":1,"seed":2}', '{"nested":{"a":1,"a":2}}',
                      '{"x":NaN}', '{"x":Infinity}', '{"x":1e999}', '[' * 2000 + ']' * 2000):
            with self.subTest(value=value[:80]), self.assertRaises(ValueError):
                strict_json(value)

    def test_tampered_manifest_and_model_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "data"
            export_dataset(data, seed=42, rows=120)
            metadata = data / "dataset.json"
            original = metadata.read_text()
            parsed = json.loads(original)
            parsed["schema_version"] = True
            metadata.write_text(json.dumps(parsed))
            with self.assertRaises(ValueError):
                verify_dataset(data)
            with self.assertRaises(ValueError):
                ResearchSession(data)
            metadata.write_text(original)
            model, _, _ = fit_baseline(generate(42, 120), verify_dataset(data)["sha256"])
            target = Path(tmp) / "model.json"
            parsed = model.to_dict()
            target.write_text(json.dumps(parsed))
            self.assertEqual(load_model(target), model)
            parsed["schema_version"] = True
            target.write_text(json.dumps(parsed))
            with self.assertRaises(ValueError):
                load_model(target)
            parsed["schema_version"] = 1
            parsed["scale"][0] = 0
            target.write_text(json.dumps(parsed))
            with self.assertRaises(ValueError):
                load_model(target)
