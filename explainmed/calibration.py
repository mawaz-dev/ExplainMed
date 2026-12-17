"""Descriptive threshold and calibration audit of fictional held-out flags."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from explainmed.dataset import read_records, verify_dataset
from explainmed.model import fit_baseline

THRESHOLDS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def validated_scores(labels, scores):
    y, p = np.asarray(labels), np.asarray(scores, dtype=float)
    if (y.ndim != 1 or p.ndim != 1 or not len(y) or len(y) != len(p)
            or not np.isin(y, [0, 1]).all() or not np.isfinite(p).all()
            or not ((p >= 0) & (p <= 1)).all()):
        raise ValueError("Expected matching binary labels and finite probabilities")
    return y.astype(int), p


def ratio(num, den):
    return float(num / den) if den else None


def threshold_metrics(labels, scores, threshold):
    y, p = validated_scores(labels, scores)
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Threshold must lie in [0, 1]")
    positive = p >= threshold
    tp = int(((y == 1) & positive).sum())
    fp = int(((y == 0) & positive).sum())
    tn = int(((y == 0) & ~positive).sum())
    fn = int(((y == 1) & ~positive).sum())
    return {"threshold": float(threshold), "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "accuracy": ratio(tp + tn, len(y)), "precision": ratio(tp, tp + fp),
            "recall": ratio(tp, tp + fn), "false_positive_rate": ratio(fp, fp + tn),
            "predicted_positive_rate": ratio(tp + fp, len(y))}


def reliability(labels, scores, bins=10):
    y, p = validated_scores(labels, scores)
    if type(bins) is not int or not 2 <= bins <= 50:
        raise ValueError("Bin count must be an integer in [2, 50]")
    # Equal-width bins: left closed, right open, except final bin includes 1.
    edges = np.linspace(0, 1, bins + 1)
    indices = np.minimum(np.searchsorted(edges, p, side="right") - 1, bins - 1)
    table, ece = [], 0.0
    for i in range(bins):
        mask = indices == i
        count = int(mask.sum())
        score = float(p[mask].mean()) if count else None
        observed = float(y[mask].mean()) if count else None
        if count:
            ece += count / len(y) * abs(score - observed)
        table.append({"lower": float(edges[i]), "upper": float(edges[i+1]),
                      "count": count, "mean_score": score, "observed_rate": observed})
    return {"bins": table, "ece": ece, "brier": float(np.mean((p-y)**2))}


def baseline_rows(directory, seed):
    verified = verify_dataset(directory)
    records = read_records(Path(directory)/"records.csv")
    model, report, predictions = fit_baseline(records, verified["sha256"], seed=seed)
    return model, report, predictions


def calibration_report(directory, seed=2026):
    model, baseline, rows = baseline_rows(directory, seed)
    y = [r["review_flag"] for r in rows]
    scores = [r["score"] for r in rows]
    dummy = [baseline["train_flag_rate"]] * len(y)
    return {"schema_version": 1, "synthetic_only": True,
            "dataset_sha256": model.dataset_sha256, "split_seed": seed,
            "partition": "held_out", "rows": len(y), "test_ids": baseline["test_ids"],
            "threshold_policy": "fixed descriptive grid; no threshold selected on held-out data",
            "thresholds": [threshold_metrics(y, scores, t) for t in THRESHOLDS],
            "logistic": reliability(y, scores),
            "training_prevalence_baseline": reliability(y, dummy)}


def draw_calibration(report, path):
    image = Image.new("RGB", (960, 560), "#142130")
    d = ImageDraw.Draw(image)
    font = ImageFont.load_default
    d.text((26, 18), "EXPLAINMED | CALIBRATION & THRESHOLDS", fill="#72d9c1", font=font(size=20))
    d.text((26, 49), f"Held-out fictional records: {report['rows']} · fixed threshold grid", fill="white", font=font(size=17))
    def plot(x, title, xlabel):
        left, top, right, bottom = x, 130, x+340, 470
        d.text((left, 91), title, fill="white", font=font(size=19))
        for i in range(6):
            v=i/5
            xx=left+round(v*340); yy=bottom-round(v*340)
            d.line((left, yy, right, yy), fill="#33485b")
            d.text((left-30, yy-8), f"{v:.1f}", fill="#b5c5d4", font=font(size=12))
            d.text((xx-10, bottom+6), f"{v:.1f}", fill="#b5c5d4", font=font(size=12))
        d.text((left+80,bottom+28), xlabel, fill="#b5c5d4", font=font(size=15))
        return lambda a,b:(left+round(a*340), bottom-round(b*340))
    p=plot(60,"Observed rate vs mean score","Mean model score")
    d.line((*p(0,0),*p(1,1)),fill="#92a2ae",width=2)
    for b in report["logistic"]["bins"]:
        if b["count"]:
            x,y=p(b["mean_score"],b["observed_rate"])
            d.ellipse((x-5,y-5,x+5,y+5),fill="#72d9c1")
    q=plot(540,"Fixed-grid trade-offs","Decision threshold")
    for key,col in [("precision","#ecc675"),("recall","#72d9c1"),("false_positive_rate","#a1bdf7")]:
        points=[q(r["threshold"],r[key]) for r in report["thresholds"] if r[key] is not None]
        if len(points)>1: d.line(points,fill=col,width=3)
        for x,y in points: d.ellipse((x-3,y-3,x+3,y+3),fill=col)
    for x, label, color in [(540,"Precision","#ecc675"), (620,"Recall","#72d9c1"), (690,"False-positive rate","#a1bdf7")]:
        d.text((x,108),label,fill=color,font=font(size=13))
    d.text((26,535),"Descriptive synthetic results; no threshold recommended. Empty bins omitted.",fill="#b5c5d4",font=font(size=14))
    image.save(path,optimize=True)


def export_calibration(directory, destination, *, seed=2026):
    report = calibration_report(directory, seed)
    out = Path(destination)
    out.mkdir(parents=True, exist_ok=False)
    (out/"calibration.json").write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False)+"\n")
    draw_calibration(report, out/"calibration.png")
    return report
