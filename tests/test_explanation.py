import csv
import json
import math

import pytest
from PIL import Image

from explainmed.dataset import Record, export_dataset, generate
from explainmed.explanation import (explain_record, verified_explanation, export_explanation,
                                    audit_explanation)
from explainmed.model import LinearModel, fit_baseline, export_baseline, sigmoid
from explainmed.__main__ import main


def test_hand_calculated_logit_contributions():
    model=LinearModel((1.,0.,0.,-1.),(2.,1.,1.,2.),(2.,-1.,3.,.5),.2,"a"*64,42)
    record=Record("SYN-000001","alpha",3.,2.,1.,1.,1)
    report=explain_record(model,record)
    assert [t["logit_contribution"] for t in report["terms"]]==[2.,-2.,3.,.5]
    assert report["reconstructed_logit"]==pytest.approx(3.7)
    assert report["model_score"]==pytest.approx(sigmoid(3.7))
    assert report["reference_score"]==pytest.approx(sigmoid(.2))
    assert report["logit_absolute_error"]<1e-12
    assert report["score_absolute_error"]<1e-12


def test_reference_profile_zero_contributions():
    m=LinearModel((1.,0.,0.,-1.),(2.,1.,1.,2.),(2.,-1.,3.,.5),.2,"a"*64,42)
    r=Record("SYN-000001","alpha",*m.mean,1)
    e=explain_record(m,r)
    assert all(t["logit_contribution"]==0 for t in e["terms"])
    assert e["model_score"]==e["reference_score"]


def test_all_held_out_explanations_reconstruct():
    records=generate(2026,1000)
    model,report,predictions=fit_baseline(records,"a"*64)
    index={r.record_id:r for r in records}
    for row in predictions:
        e=explain_record(model,index[row["record_id"]])
        assert math.isclose(e["model_score"],row["score"],abs_tol=1e-12)
        assert e["score_absolute_error"]<=1e-12
        assert e["logit_absolute_error"]<=1e-12
    assert len(predictions)==report["test_rows"]


@pytest.fixture
def trained(tmp_path):
    data,model=tmp_path/"data",tmp_path/"model"
    export_dataset(data,seed=2026,rows=120)
    report=export_baseline(data,model)
    return data,model/"model.json",report


def test_export_audit_and_animation(trained,tmp_path):
    data,model,metrics=trained
    output=tmp_path/"explanation"
    e=export_explanation(data,model,metrics["test_ids"][0],output)
    assert e["partition"]=="held_out"
    assert audit_explanation(data,model,output/"explanation.json")["status"]=="verified"
    with (output/"contributions.csv").open() as stream:
        assert len(list(csv.DictReader(stream)))==4
    with Image.open(output/"explanation.png") as chart:
        assert chart.size==(960,540)
        chart.verify()
    with Image.open(output/"explanation.gif") as gif:
        assert gif.n_frames==5
        for i in range(gif.n_frames):
            gif.seek(i)
            gif.load()
            assert gif.info["duration"]>0
    with pytest.raises(FileExistsError):
        export_explanation(data,model,metrics["test_ids"][0],output)


def test_reject_training_or_unknown_record(trained):
    data,model,metrics=trained
    for identifier in (metrics["train_ids"][0],"SYN-999999"):
        with pytest.raises(ValueError,match="held-out"):
            verified_explanation(data,model,identifier)


def test_reject_mismatched_dataset(trained,tmp_path):
    data,model,metrics=trained
    other=tmp_path/"other"
    export_dataset(other,seed=4,rows=120)
    with pytest.raises(ValueError,match="provenance"):
        verified_explanation(other,model,metrics["test_ids"][0])


def test_audit_detects_tampering(trained,tmp_path):
    data,model,metrics=trained
    output=tmp_path/"explanation"
    report=export_explanation(data,model,metrics["test_ids"][0],output)
    report["terms"][0]["logit_contribution"]+=0.1
    path=output/"explanation.json"
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError,match="differs"):
        audit_explanation(data,model,path)


def test_cli_explanation(trained,tmp_path,capsys):
    data,model,metrics=trained
    out=tmp_path/"output"
    assert main(["explain",str(data),str(model),"--record-id",metrics["test_ids"][0],"--output",str(out)])==0
    assert json.loads(capsys.readouterr().out)["record_id"]==metrics["test_ids"][0]
    assert main(["audit-explanation",str(data),str(model),str(out/"explanation.json")])==0
    assert json.loads(capsys.readouterr().out)["status"]=="verified"
