"""Closest synthetic generator-coordinate witness for a fixed linear model."""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from explainmed.dataset import FEATURES, read_records, verify_dataset
from explainmed.model import fit_baseline, split_indices

COORDINATES=("a","b","c_residual","history")
# The residual tolerance admits the existing six-decimal rounding of c and a.
LOW=np.array([-2.,-2.,-1.000001,-1.])
HIGH=-LOW


def features_from_coordinates(z):
    a,b,residual,h=map(float,z)
    return (a,b,.5*a+residual,h)


def coordinates_from_features(features):
    a,b,c,h=map(float,features)
    z=np.array([a,b,c-.5*a,h])
    if not np.isfinite(z).all() or np.any(z<LOW) or np.any(z>HIGH):
        raise ValueError("Record is outside the synthetic generator domain")
    return z


def seek_counterfactual(model,record,*,target_flag=None,mutable=COORDINATES):
    """Minimize squared Euclidean change in generator coordinates in a box.

    The target is a fixed margin beyond the 0.5 classification boundary.
    The linear constraint plus strictly convex squared distance gives a unique
    projection for feasible requests. No health or causal interpretation.
    """
    mutable=tuple(mutable)
    if len(set(mutable))!=len(mutable) or any(name not in COORDINATES for name in mutable):
        raise ValueError("Mutable coordinates must be distinct known names")
    original=coordinates_from_features(record.features())
    original_score=model.score(record.features())
    if target_flag is None:
        target_flag=int(original_score<.5)
    if type(target_flag) is not int or target_flag not in (0,1):
        raise ValueError("Target flag must be 0 or 1")
    target=.55 if target_flag==1 else .45
    sign=1 if target_flag else -1
    target_logit=math.log(target/(1-target))
    # Map standardized-feature coefficients to the independent generator axes.
    a,b,c,h=np.asarray(model.coefficients)/np.asarray(model.scale)
    direction=sign*np.array([a+.5*c,b,c,h])
    intercept=sign*(model.intercept-float(np.dot(np.asarray(model.coefficients)/np.asarray(model.scale),model.mean)))
    required=sign*target_logit
    lo,hi=LOW.copy(),HIGH.copy()
    for i,name in enumerate(COORDINATES):
        if name not in mutable:
            lo[i]=hi[i]=original[i]
    def directed_logit(z):
        return float(intercept+np.dot(direction,z))
    extreme=np.where(direction>0,hi,np.where(direction<0,lo,original))
    limit=model.score(features_from_coordinates(extreme))
    report={"schema_version":1,"synthetic_only":True,"dataset_sha256":model.dataset_sha256,
            "split_seed":model.split_seed,"record_id":record.record_id,
            "target_flag":target_flag,"target_score":target,"direction":"at_least" if sign==1 else "at_most",
            "original_score":original_score,"original_features":dict(zip(FEATURES,record.features())),
            "original_coordinates":dict(zip(COORDINATES,map(float,original))),
            "mutable_coordinates":list(mutable),"feasibility_limit_score":limit,
            "coordinate_bounds":{k:[float(a),float(b)] for k,a,b in zip(COORDINATES,lo,hi)},
            "objective":"minimum Euclidean distance in independent generator coordinates",
            "candidate":None}
    if directed_logit(original)>=required-1e-12:
        candidate=original
        status="already_satisfies"
    elif directed_logit(extreme)<required-1e-12:
        report["status"]="infeasible"
        return report
    else:
        # KKT projection: clip(original + lambda * direction, lo, hi).
        # Find a bracket via the box-saturation time, then monotone bisection.
        high=max((abs(extreme[i]-original[i])/abs(direction[i])
                  for i in range(len(direction)) if direction[i]!=0),default=0.)
        low=0.
        for _ in range(90):
            mid=(low+high)/2
            z=np.clip(original+mid*direction,lo,hi)
            if directed_logit(z)>=required:
                high=mid
            else:
                low=mid
        candidate=np.clip(original+high*direction,lo,hi)
        status="found"
    values=features_from_coordinates(candidate)
    score=model.score(values)
    if sign*(score-target)<-1e-10 or np.any(candidate<lo) or np.any(candidate>hi):
        raise RuntimeError("Counterfactual witness did not satisfy constraints")
    report.update(status=status,candidate={
        "features":dict(zip(FEATURES,values)),
        "coordinates":dict(zip(COORDINATES,map(float,candidate))),
        "feature_deltas":{k:float(v-r) for k,v,r in zip(FEATURES,values,record.features())},
        "coordinate_deltas":dict(zip(COORDINATES,map(float,candidate-original))),
        "coordinate_distance":float(np.linalg.norm(candidate-original)),
        "score":score,"predicted_flag":int(score>=.5)})
    return report


def verified_counterfactual(directory,record_id,*,seed=2026,target_flag=None,mutable=COORDINATES):
    info=verify_dataset(directory)
    records=read_records(Path(directory)/"records.csv")
    trained,_,_=fit_baseline(records,info["sha256"],seed=seed)
    _,test=split_indices(records,seed)
    for idx in test:
        if records[idx].record_id==record_id:
            result=seek_counterfactual(trained,records[idx],target_flag=target_flag,mutable=mutable)
            result["partition"]="held_out"
            return result
    raise ValueError("Record ID must belong to the reconstructed held-out split")


def draw_counterfactual(report,path):
    img=Image.new("RGB",(960,500),"#142130")
    d=ImageDraw.Draw(img)
    font=ImageFont.load_default
    d.text((28,20),"EXPLAINMED | CONSTRAINED MODEL WITNESS",fill="#72d9c1",font=font(size=22))
    d.text((28,56),f"{report['record_id']} · {report['status'].replace('_',' ')} · fictional generator domain",fill="white",font=font(size=17))
    left,right=245,855
    d.text((28,114),"Original score",fill="white",font=font(size=17))
    d.text((28,165),"Candidate score",fill="white",font=font(size=17))
    for y in (110,161):
        d.rectangle((left,y,right,y+28),fill="#304155")
    def x(v): return left+round(v*(right-left))
    original=report["original_score"]
    d.rectangle((left,110,x(original),138),fill="#a1bdf7")
    d.text((866,114),f"{original:.3f}",fill="white",font=font(size=15))
    candidate=report["candidate"]
    if candidate is not None:
        score=candidate["score"]
        d.rectangle((left,161,x(score),189),fill="#72d9c1")
        d.text((866,165),f"{score:.3f}",fill="white",font=font(size=15))
    else:
        d.text((left+8,166),"No feasible witness",fill="white",font=font(size=15))
    d.line((x(report["target_score"]),99,x(report["target_score"]),203),fill="#ecc675",width=3)
    d.text((x(report["target_score"])-50,209),f"Target {report['target_score']:.2f}",fill="#ecc675",font=font(size=15))
    for i,v in enumerate((0,.25,.5,.75,1)):
        d.text((x(v)-10,242),f"{v:g}",fill="#b5c5d4",font=font(size=12))
    d.text((28,279),"Generator-coordinate changes",fill="white",font=font(size=19))
    if candidate is not None:
        for i,name in enumerate(COORDINATES):
            col=28+i*228
            d.text((col,322),name,fill="#b5c5d4",font=font(size=16))
            d.text((col,347),f"{candidate['coordinate_deltas'][name]:+.4f}",fill="#72d9c1",font=font(size=23))
        d.text((28,408),f"Minimum coordinate distance: {candidate['coordinate_distance']:.4f}",fill="white",font=font(size=17))
    d.text((28,470),"Model arithmetic only. Not an intervention, diagnosis or recommendation.",fill="#b5c5d4",font=font(size=15))
    img.save(path,optimize=True)


def export_counterfactual(directory,record_id,destination,*,seed=2026,target_flag=None,mutable=COORDINATES):
    report=verified_counterfactual(directory,record_id,seed=seed,target_flag=target_flag,mutable=mutable)
    out=Path(destination)
    out.mkdir(parents=True,exist_ok=False)
    (out/"counterfactual.json").write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf-8")
    draw_counterfactual(report,out/"counterfactual.png")
    return report
