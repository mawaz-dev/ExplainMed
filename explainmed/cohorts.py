"""Descriptive reliability and rate uncertainty for fictional held-out cohorts."""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from explainmed.calibration import baseline_rows, threshold_metrics, validated_scores
from explainmed.dataset import COHORTS

MIN_DENOMINATOR = 20
MIN_GROUP_ROWS = 30
Z_95 = 1.959963984540054


def wilson_rate(successes, denominator, *, min_denominator=MIN_DENOMINATOR):
    """Two-sided 95% Wilson score interval; no estimate for undersized cells."""
    if (type(successes) is not int or type(denominator) is not int
            or type(min_denominator) is not int or min_denominator < 1
            or not 0 <= successes <= denominator):
        raise ValueError("Invalid binomial counts")
    result = {"successes": successes, "denominator": denominator, "estimate": None,
              "lower_95": None, "upper_95": None,
              "status": "insufficient_denominator" if denominator < min_denominator else "estimated"}
    if denominator < min_denominator:
        return result
    p = successes / denominator
    scale = 1 + Z_95**2 / denominator
    center = (p + Z_95**2 / (2*denominator)) / scale
    half = Z_95 * math.sqrt(p*(1-p)/denominator + Z_95**2/(4*denominator**2)) / scale
    result.update(estimate=p, lower_95=0.0 if successes==0 else max(0.0,center-half),
                  upper_95=1.0 if successes==denominator else min(1.0,center+half))
    return result


def cohort_metrics(rows):
    if not rows:
        counts = {"tp":0,"tn":0,"fp":0,"fn":0}
        y,p=[],[]
    else:
        y,p=validated_scores([r["review_flag"] for r in rows],[r["score"] for r in rows])
        source=threshold_metrics(y,p,0.5)
        counts={k:source[k] for k in ("tp","tn","fp","fn")}
    n=len(rows)
    tp,tn,fp,fn=(counts[k] for k in ("tp","tn","fp","fn"))
    rates={key:wilson_rate(num,den) for key,num,den in [
        ("observed_flag_rate",tp+fn,n),("predicted_flag_rate",tp+fp,n),
        ("accuracy",tp+tn,n),("recall",tp,tp+fn),
        ("false_positive_rate",fp,fp+tn),("precision",tp,tp+fp)]}
    if n < MIN_GROUP_ROWS:
        # No group-level point estimates for small groups, even if one denominator reaches 20.
        for rate in rates.values():
            rate.update(estimate=None,lower_95=None,upper_95=None,status="insufficient_group_rows")
    return {"rows":n,"confusion":counts,"rates":rates,
            "brier": float(np.mean((p-y)**2)) if n>=MIN_GROUP_ROWS else None,
            "status":"estimated" if n>=MIN_GROUP_ROWS else "insufficient_group_rows"}


def evaluate_cohorts(directory, *, seed=2026):
    model, baseline, predictions=baseline_rows(directory,seed)
    groups={cohort:cohort_metrics([r for r in predictions if r["cohort"]==cohort])
            for cohort in COHORTS}
    overall=cohort_metrics(predictions)
    if sum(g["rows"] for g in groups.values())!=overall["rows"]:
        raise RuntimeError("Cohort partition failed to cover held-out rows")
    return {"schema_version":1,"synthetic_only":True,"dataset_sha256":model.dataset_sha256,
            "split_seed":seed,"partition":"held_out","test_ids":baseline["test_ids"],
            "threshold":0.5,"min_group_rows":MIN_GROUP_ROWS,"min_rate_denominator":MIN_DENOMINATOR,
            "interval_method":"95% Wilson score interval; descriptive conditional on fitted model",
            "overall":overall,"cohorts":groups}


def draw_cohorts(report,path):
    img=Image.new("RGB",(960,530),"#142130")
    d=ImageDraw.Draw(img)
    font=ImageFont.load_default
    d.text((30,20),"EXPLAINMED | FICTIONAL COHORT EVALUATION",fill="#72d9c1",font=font(size=21))
    d.text((30,55),"Held-out rates and 95% Wilson intervals · fixed threshold 0.5",fill="white",font=font(size=17))
    group_colors={"alpha":"#72d9c1","beta":"#a1bdf7"}
    for i,(name,group) in enumerate(report["cohorts"].items()):
        d.text((30+i*270,90),f"{name.title()} (n={group['rows']})",fill=group_colors[name],font=font(size=17))
    left,right=260,830
    for i in range(6):
        x=left+round(i/5*(right-left))
        d.line((x,135,x,455),fill="#34475a")
        d.text((x-12,463),f"{i/5:.1f}",fill="#b5c5d4",font=font(size=12))
    for i,(key,label) in enumerate([("accuracy","Accuracy"),("recall","Recall"),
                                    ("false_positive_rate","False-positive rate"),("precision","Precision")]):
        y=160+i*78
        d.text((30,y+13),label,fill="#e3ebf4",font=font(size=18))
        for j,(name,group) in enumerate(report["cohorts"].items()):
            rate=group["rates"][key]
            row=y+j*26
            if rate["estimate"] is None:
                d.text((left,row-6),"Not estimated",fill=group_colors[name],font=font(size=14))
                continue
            def x(v): return left+round(v*(right-left))
            lo,hi,mid=map(x,(rate["lower_95"],rate["upper_95"],rate["estimate"]))
            c=group_colors[name]
            d.line((lo,row,hi,row),fill=c,width=3)
            d.line((lo,row-5,lo,row+5),fill=c,width=2)
            d.line((hi,row-5,hi,row+5),fill=c,width=2)
            d.ellipse((mid-5,row-5,mid+5,row+5),fill=c)
            d.text((right+12,row-8),f"{rate['estimate']:.2f}",fill=c,font=font(size=14))
    d.text((30,500),"Intervals are descriptive, not tests of cohort differences. Cohorts are artificial.",fill="#b5c5d4",font=font(size=14))
    img.save(path,optimize=True)


def export_cohorts(directory,destination,*,seed=2026):
    report=evaluate_cohorts(directory,seed=seed)
    out=Path(destination)
    out.mkdir(parents=True,exist_ok=False)
    (out/"cohorts.json").write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+"\n")
    draw_cohorts(report,out/"cohorts.png")
    return report
