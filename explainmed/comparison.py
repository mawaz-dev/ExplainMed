"""Paired stratified cross-validation on the baseline training partition only."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from PIL import Image, ImageDraw, ImageFont

from explainmed.dataset import FEATURES, read_records, verify_dataset
from explainmed.model import classification_metrics, split_indices

ALGORITHMS = ("prevalence", "logistic", "quadratic_logistic", "random_forest")
METRICS = ("accuracy", "balanced_accuracy", "roc_auc", "brier", "log_loss")


def estimators(seed):
    def logistic():
        return LogisticRegression(max_iter=1000, random_state=seed)
    return {
        "prevalence": DummyClassifier(strategy="prior"),
        "logistic": make_pipeline(StandardScaler(), logistic()),
        "quadratic_logistic": make_pipeline(PolynomialFeatures(degree=2, include_bias=False),
                                           StandardScaler(), logistic()),
        "random_forest": RandomForestClassifier(n_estimators=100, min_samples_leaf=5,
                                                random_state=seed, n_jobs=1),
    }


def compare_models(records, dataset_sha256, *, seed=2026, folds=5):
    if type(folds) is not int or not 2 <= folds <= 10:
        raise ValueError("Fold count must be in [2, 10]")
    train, held_out = split_indices(records, seed)
    X = np.array([records[i].features() for i in train])
    y = np.array([records[i].review_flag for i in train])
    ids = [records[i].record_id for i in train]
    if np.bincount(y, minlength=2).min() < folds:
        raise ValueError("Each training class needs at least one row per fold")
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    oof = {name: np.full(len(train), np.nan) for name in ALGORITHMS}
    fold_results = []
    for number, (fit, validation) in enumerate(splitter.split(X, y), 1):
        result = {"fold": number, "fit_ids": [ids[i] for i in fit],
                  "validation_ids": [ids[i] for i in validation], "metrics": {}}
        for name, estimator in estimators(seed).items():
            estimator.fit(X[fit], y[fit])
            prob = estimator.predict_proba(X[validation])[:, 1]
            if not np.isnan(oof[name][validation]).all():
                raise RuntimeError("OOF prediction assigned twice")
            oof[name][validation] = prob
            result["metrics"][name] = classification_metrics(y[validation], prob)
        fold_results.append(result)
    summaries = {}
    for name, values in oof.items():
        if not np.isfinite(values).all():
            raise RuntimeError("Missing OOF prediction")
        summaries[name] = {
            "oof_metrics": classification_metrics(y, values),
            "fold_summary": {metric: {
                "mean": float(np.mean([r["metrics"][name][metric] for r in fold_results])),
                "sample_std": float(np.std([r["metrics"][name][metric] for r in fold_results], ddof=1))}
                for metric in METRICS}}
    report = {"schema_version": 1, "synthetic_only": True, "dataset_sha256": dataset_sha256,
              "split_seed": seed, "fold_count": folds, "features": list(FEATURES),
              "partition": "training_only_cv", "training_rows": len(train),
              "excluded_held_out_rows": len(held_out), "training_ids": ids,
              "excluded_held_out_ids": [records[i].record_id for i in held_out],
              "policy": "fixed algorithms; no hyperparameter search or final test evaluation",
              "folds": fold_results, "algorithms": summaries}
    predictions = [{"record_id": identifier, "review_flag": int(y[i]),
                    **{name: float(oof[name][i]) for name in ALGORITHMS}}
                   for i, identifier in enumerate(ids)]
    return report, predictions


def draw_comparison(report, path):
    img=Image.new("RGB",(960,500),"#142130")
    d=ImageDraw.Draw(img)
    font=ImageFont.load_default
    d.text((30,20),"EXPLAINMED | PAIRED MODEL COMPARISON",fill="#72d9c1",font=font(size=22))
    d.text((30,56),f"{report['fold_count']}-fold training-only CV · {report['training_rows']} fictional records",fill="white",font=font(size=17))
    for x,title in [(280,"OOF ROC AUC (higher)"),(620,"OOF Brier loss (lower)")]:
        d.text((x,106),title,fill="#e3ebf4",font=font(size=19))
        d.text((x,136),"0",fill="#b5c5d4",font=font(size=13))
        d.text((x+248,136),"1",fill="#b5c5d4",font=font(size=13))
    labels={"prevalence":"Prevalence baseline","logistic":"Logistic regression",
            "quadratic_logistic":"Quadratic logistic","random_forest":"Random forest"}
    for i,name in enumerate(ALGORITHMS):
        y=175+i*66
        d.text((30,y+3),labels[name],fill="white",font=font(size=18))
        for x,key,color in [(280,"roc_auc","#72d9c1"),(620,"brier","#a1bdf7")]:
            v=report["algorithms"][name]["oof_metrics"][key]
            d.rectangle((x,y,x+250,y+26),fill="#304155")
            d.rectangle((x,y,x+round(250*v),y+26),fill=color)
            d.text((x+258,y+4),f"{v:.3f}",fill="white",font=font(size=15))
    d.text((30,455),"Same folds for every algorithm. The original held-out partition was excluded.",fill="#b5c5d4",font=font(size=15))
    img.save(path,optimize=True)


def export_comparison(directory, destination, *, seed=2026, folds=5):
    import csv
    data = verify_dataset(directory)
    report, predictions = compare_models(read_records(Path(directory)/"records.csv"),
                                         data["sha256"],seed=seed,folds=folds)
    out=Path(destination)
    out.mkdir(parents=True,exist_ok=False)
    (out/"comparison.json").write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+"\n")
    with (out/"oof-predictions.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(predictions[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(predictions)
    draw_comparison(report,out/"comparison.png")
    return report
