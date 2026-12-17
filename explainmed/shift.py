"""Controlled, paired measurement stress tests of fictional held-out signals."""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from explainmed.dataset import FEATURES, read_records, verify_dataset
from explainmed.model import classification_metrics, fit_baseline, split_indices

SCENARIOS = ("unchanged", "offset_a", "attenuate_b", "zero_history", "bounded_noise")
DESCRIPTIONS = {
    "unchanged": "Unmodified held-out records",
    "offset_a": "Add 1 to signal_a",
    "attenuate_b": "Retain 40% of signal_b",
    "zero_history": "Replace history_index with zero",
    "bounded_noise": "Independent uniform noise in [-0.75, 0.75] per signal",
}


def perturb(features, scenario, rng):
    x = np.array(features, dtype=float, copy=True)
    if x.shape != (len(FEATURES),) or not np.isfinite(x).all() or np.any(np.abs(x)>5):
        raise ValueError("Expected four finite synthetic signals in [-5,5]")
    if scenario == "offset_a":
        x[0] += 1
    elif scenario == "attenuate_b":
        x[1] *= .4
    elif scenario == "zero_history":
        x[3] = 0
    elif scenario == "bounded_noise":
        x += rng.uniform(-.75, .75, size=len(FEATURES))
    elif scenario != "unchanged":
        raise ValueError("Unknown shift scenario")
    clipped = np.clip(x, -5, 5)
    return tuple(map(float, clipped)), int(np.count_nonzero(x != clipped))


def evaluate_shift(directory, *, seed=2026, noise_seed=123):
    if type(noise_seed) is not int or not 0 <= noise_seed < 2**32:
        raise ValueError("Noise seed must be an unsigned 32-bit integer")
    info=verify_dataset(directory)
    records=read_records(Path(directory)/"records.csv")
    trained, baseline, _=fit_baseline(records,info["sha256"],seed=seed)
    _, test=split_indices(records,seed)
    rows=[records[i] for i in test]
    labels=np.array([r.review_flag for r in rows])
    original=np.array([r.features() for r in rows])
    base_scores=np.array([trained.score(r.features()) for r in rows])
    base_metrics=classification_metrics(labels,base_scores)
    results={}
    paired=[]
    for name in SCENARIOS:
        rng=np.random.default_rng(noise_seed)
        transformed=[perturb(r.features(),name,rng) for r in rows]
        values=np.array([x for x,_ in transformed])
        scores=np.array([trained.score(x) for x,_ in transformed])
        metrics=classification_metrics(labels,scores)
        flips=(scores>=.5)!=(base_scores>=.5)
        results[name]={
            "description":DESCRIPTIONS[name],"rows":len(rows),
            "clipped_values":sum(n for _,n in transformed),
            "metrics":metrics,
            "delta_from_unchanged":{k:metrics[k]-base_metrics[k] for k in
                                    ("accuracy","roc_auc","brier","log_loss")},
            "score_mean":float(scores.mean()),
            "mean_absolute_score_change":float(np.abs(scores-base_scores).mean()),
            "flag_flip_rate":float(flips.mean()),
            "features":{feature:{"original_mean":float(original[:,i].mean()),
                                 "shifted_mean":float(values[:,i].mean()),
                                 "mean_absolute_change":float(np.abs(values[:,i]-original[:,i]).mean())}
                        for i,feature in enumerate(FEATURES)}
        }
        for r,score,ref,flip in zip(rows,scores,base_scores,flips):
            paired.append({"scenario":name,"record_id":r.record_id,"review_flag":r.review_flag,
                           "unchanged_score":float(ref),"shifted_score":float(score),
                           "flag_flipped":int(flip)})
    if results["unchanged"]["metrics"] != baseline["logistic"]:
        raise RuntimeError("Unchanged scores did not reproduce baseline")
    return {"schema_version":1,"synthetic_only":True,"dataset_sha256":info["sha256"],
            "split_seed":seed,"noise_seed":noise_seed,"partition":"paired_held_out_measurements",
            "rows_per_scenario":len(rows),"threshold":.5,"test_ids":baseline["test_ids"],
            "model_policy":"single original training-only model; no refitting",
            "label_policy":"original synthetic flags unchanged; measurement perturbation only",
            "scenarios":results}, paired


def draw_shift(report,path):
    img=Image.new("RGB",(1000,510),"#142130")
    d=ImageDraw.Draw(img)
    font=ImageFont.load_default
    d.text((28,20),"EXPLAINMED | CONTROLLED MEASUREMENT SHIFT",fill="#72d9c1",font=font(size=22))
    d.text((28,56),f"Paired held-out records: {report['rows_per_scenario']} · one frozen model",fill="white",font=font(size=17))
    labels=["Unchanged","+1 signal A","40% signal B","Zero history","Uniform noise"]
    for x,label in [(290,"ROC AUC (higher)"),(650,"Brier loss (lower)")]:
        d.text((x,104),label,fill="#e3ebf4",font=font(size=18))
        d.text((x,130),"0",fill="#b5c5d4",font=font(size=12))
        d.text((x+248,130),"1",fill="#b5c5d4",font=font(size=12))
    for i,(name,label) in enumerate(zip(SCENARIOS,labels)):
        y=155+i*58
        row=report["scenarios"][name]
        d.text((28,y+2),label,fill="white",font=font(size=17))
        for x,key,col in [(290,"roc_auc","#72d9c1"),(650,"brier","#a1bdf7")]:
            v=row["metrics"][key]
            d.rectangle((x,y,x+250,y+24),fill="#304155")
            if v>0: d.rectangle((x,y,x+round(v*250),y+24),fill=col)
            d.text((x+258,y+3),f"{v:.3f}",fill="white",font=font(size=15))
    d.text((28,474),"Original fictional labels are frozen. Not a clinical validation or true population shift.",fill="#b5c5d4",font=font(size=15))
    img.save(path,optimize=True)


def export_shift(directory,destination,*,seed=2026,noise_seed=123):
    import csv
    report, paired=evaluate_shift(directory,seed=seed,noise_seed=noise_seed)
    out=Path(destination)
    out.mkdir(parents=True,exist_ok=False)
    (out/"shift.json").write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf-8")
    with (out/"paired-scores.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(paired[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(paired)
    draw_shift(report,out/"shift.png")
    return report
