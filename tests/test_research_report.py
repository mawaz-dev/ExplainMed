import json
from pathlib import Path
import tempfile

import pytest

from explainmed.dataset import export_dataset
from explainmed.registry import register_experiment
from scripts.research_report import summarize_run, render_markdown


@pytest.fixture(scope="module")
def registered():
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        export_dataset(root / "data", seed=2026, rows=300)
        yield Path(register_experiment(root / "data", root / "registry")["directory"])


def test_verified_report_reconciles(registered):
    r = summarize_run(registered)
    assert r["synthetic_only"] and r["verification"]["replayed"]
    assert r["verification"]["structured_artifacts_replayed"] == 14
    assert r["partition"] == {"train": 225, "held_out": 75}
    assert sum(x["rows"] for x in r["cohorts"].values()) == 75
    assert r["shift"]["unchanged"]["auc_delta"] == 0
    assert len(r["training_only_cv"]) == 4
    markdown = render_markdown(r)
    assert "No patient data" in markdown
    assert "Training-only cross-validation" in markdown
    assert r["run_id"] in markdown
    assert render_markdown(r) == markdown


def test_tampered_run_cannot_be_reported(registered):
    path = registered / "calibration/calibration.json"
    original = path.read_bytes()
    try:
        report = json.loads(original)
        report["logistic"]["ece"] = 0
        path.write_text(json.dumps(report))
        with pytest.raises(ValueError, match="integrity"):
            summarize_run(registered)
    finally:
        path.write_bytes(original)
