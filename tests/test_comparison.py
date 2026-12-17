from dataclasses import replace
import csv
import json
import pytest
from PIL import Image
from explainmed.comparison import ALGORITHMS, compare_models, export_comparison
from explainmed.dataset import generate, export_dataset
from explainmed.model import classification_metrics, split_indices
from explainmed.__main__ import main

HASH="b"*64


def test_oof_coverage_and_matched_partitions():
    records=generate(42,160)
    report,predictions=compare_models(records,HASH,folds=4)
    train=set(report["training_ids"])
    held=set(report["excluded_held_out_ids"])
    assert train.isdisjoint(held) and len(held)==40
    seen=set()
    for fold in report["folds"]:
        validate=set(fold["validation_ids"])
        fit=set(fold["fit_ids"])
        assert fit.isdisjoint(validate) and fit|validate==train
        assert not seen&validate
        seen|=validate
        assert set(fold["metrics"])==set(ALGORITHMS)
    assert seen==train=={r["record_id"] for r in predictions}
    for name in ALGORITHMS:
        actual=classification_metrics([r["review_flag"] for r in predictions],
                                      [r[name] for r in predictions])
        assert actual==report["algorithms"][name]["oof_metrics"]


def test_locked_holdout_does_not_affect_cv():
    records=generate(42,120)
    _, test=split_indices(records,2026)
    test=set(test)
    changed=[replace(r,signal_a=5.0) if i in test else r for i,r in enumerate(records)]
    a=compare_models(records,HASH,folds=3)
    b=compare_models(changed,HASH,folds=3)
    assert a==b


@pytest.mark.parametrize("folds",[1,11,2.5])
def test_bad_folds(folds):
    with pytest.raises(ValueError):
        compare_models(generate(42,120),HASH,folds=folds)


def test_cli_export(tmp_path,capsys):
    data=tmp_path/"data"
    export_dataset(data,seed=42,rows=120)
    out=tmp_path/"cv"
    assert main(["compare",str(data),"--folds","3","--output",str(out)])==0
    data_out=json.loads(capsys.readouterr().out)
    assert data_out["training_rows"]==90
    assert data_out==json.loads((out/"comparison.json").read_text())
    with (out/"oof-predictions.csv").open() as f:
        assert len(list(csv.DictReader(f)))==90
    with Image.open(out/"comparison.png") as chart:
        chart.verify()
