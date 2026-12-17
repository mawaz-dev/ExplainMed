import json
import pytest
from PIL import Image
from explainmed.calibration import threshold_metrics, reliability, export_calibration
from explainmed.dataset import export_dataset
from explainmed.__main__ import main


def test_threshold_boundary_and_undefined_rates():
    row=threshold_metrics([0,0,1,1],[.1,.5,.5,.9],.5)
    assert (row["tn"],row["fp"],row["fn"],row["tp"]) == (1,1,0,2)
    assert row["precision"] == pytest.approx(2/3)
    assert threshold_metrics([0,1],[.1,.2],1)["precision"] is None
    assert threshold_metrics([0,0],[.1,.2],.5)["recall"] is None


def test_reliability_boundary_and_empty_bin():
    r=reliability([0,1,1],[0,.5,1],4)
    assert [b["count"] for b in r["bins"]] == [1,0,1,1]
    assert r["bins"][1]["observed_rate"] is None
    assert r["ece"] == pytest.approx(1/6)
    assert r["brier"] == pytest.approx(1/12)


@pytest.mark.parametrize("labels,scores", [([],[]),([0],[2]),([2],[.5]),([0],[float("nan")]),([0,1],[.5])])
def test_invalid_input(labels,scores):
    with pytest.raises(ValueError):
        reliability(labels,scores)


def test_export_and_cli(tmp_path,capsys):
    data=tmp_path/"dataset"
    export_dataset(data,seed=2026,rows=120)
    out=tmp_path/"audit"
    assert main(["calibrate",str(data),"--output",str(out)]) == 0
    report=json.loads(capsys.readouterr().out)
    assert report == json.loads((out/"calibration.json").read_text())
    assert report["partition"]=="held_out" and report["rows"]==30
    assert sum(b["count"] for b in report["logistic"]["bins"])==30
    assert all(sum(r[k] for k in ("tn","tp","fn","fp"))==30 for r in report["thresholds"])
    with Image.open(out/"calibration.png") as img:
        img.verify()
    with pytest.raises(FileExistsError):
        export_calibration(data,out)
