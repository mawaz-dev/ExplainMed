import csv
import json
import numpy as np
import pytest
from PIL import Image
from explainmed.dataset import export_dataset
from explainmed.shift import SCENARIOS, perturb, evaluate_shift, export_shift
from explainmed.__main__ import main


def test_transform_contract():
    rng=np.random.default_rng(123)
    x=(5.,2.,0.,.8)
    assert perturb(x,"unchanged",rng)==(x,0)
    assert perturb(x,"offset_a",rng)==(x,1)
    assert perturb(x,"attenuate_b",rng)[0]==(5.,.8,0.,.8)
    assert perturb(x,"zero_history",rng)[0]==(5.,2.,0.,0.)
    with pytest.raises(ValueError):
        perturb(x,"bad",rng)
    with pytest.raises(ValueError):
        perturb((float("nan"),0.,0.,0.),"unchanged",rng)


def test_paired_reproduction(tmp_path):
    data=tmp_path/"data"
    export_dataset(data,seed=2026,rows=120)
    report,paired=evaluate_shift(data)
    assert (report,paired)==evaluate_shift(data)
    assert report["rows_per_scenario"]==30
    assert len(paired)==len(SCENARIOS)*30
    base=report["scenarios"]["unchanged"]
    assert base["mean_absolute_score_change"]==base["flag_flip_rate"]==0
    assert all(x==0 for x in base["delta_from_unchanged"].values())
    for name in SCENARIOS:
        selected=[r for r in paired if r["scenario"]==name]
        assert [r["record_id"] for r in selected]==report["test_ids"]
        assert [r["review_flag"] for r in selected]==[r["review_flag"] for r in paired[:30]]
        assert sum(r["flag_flipped"] for r in selected)/30==report["scenarios"][name]["flag_flip_rate"]
    other,_=evaluate_shift(data,noise_seed=122)
    assert other["scenarios"]["bounded_noise"]!=report["scenarios"]["bounded_noise"]
    assert other["scenarios"]["offset_a"]==report["scenarios"]["offset_a"]


def test_export_and_cli(tmp_path,capsys):
    data=tmp_path/"data"
    export_dataset(data,seed=42,rows=120)
    out=tmp_path/"out"
    assert main(["shift",str(data),"--output",str(out)])==0
    report=json.loads(capsys.readouterr().out)
    assert report==json.loads((out/"shift.json").read_text())
    with (out/"paired-scores.csv").open() as f:
        assert len(list(csv.DictReader(f)))==150
    with Image.open(out/"shift.png") as img:
        img.verify()
    with pytest.raises(FileExistsError):
        export_shift(data,out)
    with pytest.raises(ValueError):
        evaluate_shift(data,noise_seed=-1)
