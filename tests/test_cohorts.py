import json
import pytest
from PIL import Image
from explainmed.cohorts import wilson_rate, cohort_metrics, export_cohorts, evaluate_cohorts
from explainmed.dataset import export_dataset
from explainmed.__main__ import main


def test_wilson_known_and_boundary():
    r=wilson_rate(50,100)
    assert r["estimate"]==.5
    assert r["lower_95"]==pytest.approx(.4038315,rel=1e-6)
    assert r["upper_95"]==pytest.approx(.5961685,rel=1e-6)
    assert wilson_rate(0,20)["lower_95"]==0
    assert wilson_rate(20,20)["upper_95"]==1
    assert wilson_rate(19,19)["estimate"] is None


@pytest.mark.parametrize("numerator,denominator",[(3,2),(-1,20),(0,-1),(1.5,30)])
def test_invalid_counts(numerator,denominator):
    with pytest.raises(ValueError):
        wilson_rate(numerator,denominator)


def test_small_group_and_class_suppression():
    small=cohort_metrics([{"review_flag":1,"score":.7}]*29)
    assert small["brier"] is None
    assert all(r["estimate"] is None for r in small["rates"].values())
    assert cohort_metrics([])["rows"]==0
    large=cohort_metrics([{"review_flag":1,"score":.7}]*40)
    assert large["rates"]["recall"]["estimate"]==1
    assert large["rates"]["false_positive_rate"]["estimate"] is None
    assert large["rates"]["false_positive_rate"]["denominator"]==0


def test_partition_totals_and_reproduction(tmp_path):
    data=tmp_path/"data"
    export_dataset(data,seed=2026,rows=1000)
    r=evaluate_cohorts(data)
    assert r["overall"]["rows"]==250
    assert sum(g["rows"] for g in r["cohorts"].values())==250
    for key in ("tp","tn","fp","fn"):
        assert sum(g["confusion"][key] for g in r["cohorts"].values())==r["overall"]["confusion"][key]
    assert r==evaluate_cohorts(data)
    assert len(set(r["test_ids"]))==250


def test_export_cli(tmp_path,capsys):
    data=tmp_path/"data"
    export_dataset(data,seed=2026,rows=120)
    out=tmp_path/"out"
    assert main(["cohorts",str(data),"--output",str(out)])==0
    report=json.loads(capsys.readouterr().out)
    assert report==json.loads((out/"cohorts.json").read_text())
    with Image.open(out/"cohorts.png") as img:
        img.verify()
    with pytest.raises(FileExistsError):
        export_cohorts(data,out)
