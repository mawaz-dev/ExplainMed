import csv
from dataclasses import replace
import json

import numpy as np
import pytest
from PIL import Image

from explainmed.dataset import generate, export_dataset, FEATURES
from explainmed.model import fit_baseline, export_baseline, load_model, sigmoid, classification_metrics

HASH = "a"*64


def test_split_scaling_and_provenance():
    records = generate(2026, 1000)
    model, report, predictions = fit_baseline(records, HASH)
    train, test = set(report["train_ids"]), set(report["test_ids"])
    assert len(train) == 750 and len(test) == 250
    assert not train & test
    assert train | test == {r.record_id for r in records}
    assert {r["record_id"] for r in predictions} == test
    X = np.array([r.features() for r in records if r.record_id in train])
    assert np.allclose(model.mean, X.mean(axis=0))
    assert np.allclose(model.scale, X.std(axis=0))
    assert len(model.coefficients) == len(FEATURES)
    assert report["dataset_sha256"] == HASH
    assert 0 <= report["logistic"]["roc_auc"] <= 1
    assert report["prevalence_baseline"]["roc_auc"] == pytest.approx(.5)


def test_held_out_features_do_not_change_model():
    records = generate(42, 300)
    model, report, _ = fit_baseline(records, HASH)
    test = set(report["test_ids"])
    modified = [replace(r, signal_a=4.0) if r.record_id in test else r for r in records]
    same, new_report, _ = fit_baseline(modified, HASH)
    assert same == model
    assert new_report["train_ids"] == report["train_ids"]
    assert new_report["test_ids"] == report["test_ids"]


def test_metrics_independent_confusion():
    y = [0,0,1,1]
    p = [0.1,0.8,0.4,0.9]
    m = classification_metrics(y, p)
    assert m["confusion"] == {"tn":1,"fp":1,"fn":1,"tp":1}
    assert m["accuracy"] == m["recall"] == m["precision"] == .5
    assert m["brier"] == pytest.approx(sum((a-b)**2 for a,b in zip(y,p))/4)


def test_export_and_portable_replay(tmp_path):
    data, out = tmp_path/"data", tmp_path/"out"
    provenance = export_dataset(data, seed=42, rows=120)
    report = export_baseline(data, out)
    model = load_model(out/"model.json")
    assert model.dataset_sha256 == provenance["sha256"]
    records = {r.record_id:r for r in generate(42,120)}
    with (out/"predictions.csv").open() as f:
        predictions = list(csv.DictReader(f))
    assert len(predictions) == report["test_rows"]
    for row in predictions:
        assert float(row["score"]) == pytest.approx(model.score(records[row["record_id"]].features()))
    with Image.open(out/"evaluation.png") as chart:
        assert chart.size == (900,480)
        chart.verify()
    with pytest.raises(FileExistsError):
        export_baseline(data, out)


@pytest.mark.parametrize("field,value",[("scale",[0,1,1,1]),("coefficients",[1,2,3]),
                                         ("intercept",float("inf")),("features",["a","b","c","d"]),
                                         ("synthetic_only",False)])
def test_invalid_model_rejected(tmp_path,field,value):
    model,_,_ = fit_baseline(generate(1,120),HASH)
    payload=model.to_dict()
    payload[field]=value
    path=tmp_path/"model.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        load_model(path)


def test_degenerate_dataset_and_input_rejected():
    data = [replace(r,review_flag=0) for r in generate(5,100)]
    with pytest.raises(ValueError,match="class"):
        fit_baseline(data,HASH)
    model,_,_ = fit_baseline(generate(7,120),HASH)
    with pytest.raises(ValueError):
        model.score([float("nan"),0,0,0])
    with pytest.raises(ValueError):
        model.score([0,0,0])
    assert sigmoid(1000)==1 and sigmoid(-1000)==0
