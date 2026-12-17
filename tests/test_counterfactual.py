import json
import math
import pytest
from PIL import Image
from explainmed.counterfactual import (COORDINATES,seek_counterfactual,
    verified_counterfactual,coordinates_from_features)
from explainmed.dataset import Record,generate,export_dataset
from explainmed.model import LinearModel,fit_baseline
from explainmed.__main__ import main


def simple_model(coefs):
    return LinearModel((0.,)*4,(1.,)*4,coefs,0.,"a"*64,2026)


def test_exact_unconstrained_projection():
    model=simple_model((1.,1.,0.,0.))
    rec=Record("SYN-000001","alpha",0.,0.,0.,0.,0)
    r=seek_counterfactual(model,rec,target_flag=1)
    assert r["status"]=="found"
    desired=math.log(.55/.45)
    assert r["candidate"]["coordinates"]["a"]==pytest.approx(desired/2)
    assert r["candidate"]["coordinates"]["b"]==pytest.approx(desired/2)
    assert r["candidate"]["coordinate_distance"]==pytest.approx(desired/math.sqrt(2))
    assert r["candidate"]["features"]["signal_c"]==pytest.approx(desired/4)
    assert r["candidate"]["score"]==pytest.approx(.55)


def test_infeasible_and_already_satisfies():
    model=simple_model((1.,0.,0.,0.))
    rec=Record("SYN-000001","alpha",1.,0.,.5,0.,0)
    already=seek_counterfactual(model,rec,target_flag=1,mutable=())
    assert already["status"]=="already_satisfies" and already["candidate"]["coordinate_distance"]==0
    impossible=seek_counterfactual(model,rec,target_flag=0,mutable=("b",))
    assert impossible["status"]=="infeasible" and impossible["candidate"] is None
    with pytest.raises(ValueError):
        seek_counterfactual(model,rec,mutable=("bad",))


def test_box_saturation():
    model=simple_model((1.,1.,0.,0.))
    rec=Record("SYN-000001","alpha",1.99,-1.99, .995,0.,0)
    r=seek_counterfactual(model,rec,target_flag=1)
    assert r["candidate"]["coordinates"]["a"]==pytest.approx(2.)
    assert r["candidate"]["coordinates"]["b"]==pytest.approx(math.log(.55/.45)-2)
    assert r["candidate"]["score"]==pytest.approx(.55)


def test_all_heldout_witnesses_reconstruct():
    records=generate(2026,120)
    model,report,predictions=fit_baseline(records,"a"*64)
    lookup={r.record_id:r for r in records}
    for pred in predictions:
        r=seek_counterfactual(model,lookup[pred["record_id"]])
        if r["candidate"] is not None:
            candidate=r["candidate"]
            values=tuple(candidate["features"][k] for k in ("signal_a","signal_b","signal_c","history_index"))
            assert model.score(values)==pytest.approx(candidate["score"])
            coordinates_from_features(values)
            assert candidate["predicted_flag"]==r["target_flag"]
        else:
            assert r["status"]=="infeasible"


def test_heldout_and_cli(tmp_path,capsys):
    data=tmp_path/"data";out=tmp_path/"out"
    info=export_dataset(data,seed=2026,rows=120)
    _,report,_=fit_baseline(generate(2026,120),info["sha256"])
    identifier=report["test_ids"][0]
    assert main(["counterfactual",str(data),"--record-id",identifier,"--output",str(out)])==0
    payload=json.loads(capsys.readouterr().out)
    assert payload==json.loads((out/"counterfactual.json").read_text())
    with Image.open(out/"counterfactual.png") as img:
        img.verify()
    with pytest.raises(ValueError,match="held-out"):
        verified_counterfactual(data,report["train_ids"][0])
    with pytest.raises(ValueError):
        verified_counterfactual(data,identifier,target_flag=2)
