"""Leakage-safe baseline evaluation and portable logistic regression model."""
from __future__ import annotations

import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, brier_score_loss,
                             f1_score, log_loss, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from explainmed.dataset import FEATURES, Record, read_records, verify_dataset
from explainmed.validation import strict_json

MODEL_SCHEMA = 1


def sigmoid(logit: float) -> float:
    if logit >= 0:
        return 1 / (1 + math.exp(-logit))
    exp = math.exp(logit)
    return exp / (1 + exp)


@dataclass(frozen=True)
class LinearModel:
    mean: tuple[float, ...]
    scale: tuple[float, ...]
    coefficients: tuple[float, ...]
    intercept: float
    dataset_sha256: str
    split_seed: int

    def logit(self, features) -> float:
        values = tuple(features)
        if len(values) != len(FEATURES) or any(
                type(x) not in (int, float) or not math.isfinite(x) or not -5 <= x <= 5
                for x in values):
            raise ValueError("Expected four finite dimensionless signals in [-5,5]")
        return self.intercept + math.fsum(
            weight * (value - center) / scale for weight, value, center, scale
            in zip(self.coefficients, values, self.mean, self.scale))

    def score(self, features) -> float:
        return sigmoid(self.logit(features))

    def to_dict(self) -> dict:
        return {"schema_version": MODEL_SCHEMA, "synthetic_only": True,
                "algorithm": "standardized_logistic_regression",
                "features": list(FEATURES), "mean": list(self.mean), "scale": list(self.scale),
                "coefficients": list(self.coefficients), "intercept": self.intercept,
                "dataset_sha256": self.dataset_sha256, "split_seed": self.split_seed}


def load_model(path: str | Path) -> LinearModel:
    file = Path(path)
    if file.stat().st_size > 16_384:
        raise ValueError("Model JSON exceeds size limit")
    try:
        data = strict_json(file.read_text(encoding="utf-8"))
        if (type(data) is not dict or type(data["schema_version"]) is not int or data["schema_version"] != MODEL_SCHEMA
                or data["synthetic_only"] is not True
                or data["algorithm"] != "standardized_logistic_regression"
                or data["features"] != list(FEATURES)):
            raise ValueError("Invalid model schema")
        arrays = []
        for key in ("mean", "scale", "coefficients"):
            values = data[key]
            if (not isinstance(values, list) or len(values) != len(FEATURES)
                    or any(type(x) not in (float, int) or not math.isfinite(x) or abs(x)>1e6 for x in values)):
                raise ValueError(f"Invalid model {key}")
            arrays.append(tuple(float(x) for x in values))
        if any(s < 1e-12 for s in arrays[1]):
            raise ValueError("Invalid feature scales")
        intercept = data["intercept"]
        seed, digest = data["split_seed"], data["dataset_sha256"]
        if (type(intercept) not in (float, int) or not math.isfinite(intercept)
                or abs(intercept)>1e6 or type(seed) is not int or not 0 <= seed < 2**32
                or type(digest) is not str or not re.fullmatch(r"[0-9a-f]{64}", digest)):
            raise ValueError("Invalid model metadata")
        model = LinearModel(*arrays, float(intercept), digest, seed)
        if set(data) != set(model.to_dict()):
            raise ValueError("Unexpected model fields")
        return model
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError("Invalid model JSON") from exc


def classification_metrics(labels, probabilities) -> dict:
    y, p = np.asarray(labels), np.asarray(probabilities)
    predicted = (p >= 0.5).astype(int)
    return {"accuracy": float(accuracy_score(y, predicted)),
            "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
            "precision": float(precision_score(y, predicted, zero_division=0)),
            "recall": float(recall_score(y, predicted, zero_division=0)),
            "f1": float(f1_score(y, predicted, zero_division=0)),
            "roc_auc": float(roc_auc_score(y, p)),
            "brier": float(brier_score_loss(y, p)),
            "log_loss": float(log_loss(y, p, labels=[0, 1])),
            "confusion": {"tn": int(((y == 0) & (predicted == 0)).sum()),
                          "fp": int(((y == 0) & (predicted == 1)).sum()),
                          "fn": int(((y == 1) & (predicted == 0)).sum()),
                          "tp": int(((y == 1) & (predicted == 1)).sum())}}


def split_indices(records: list[Record], seed: int):
    """Shared deterministic split contract for training and explanation auditing."""
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Split seed must be an unsigned 32-bit integer")
    if len(records) < 80 or len({r.record_id for r in records}) != len(records):
        raise ValueError("Need at least 80 unique records")
    y = np.array([r.review_flag for r in records], dtype=int)
    if min(int((y == 0).sum()), int((y == 1).sum())) < 8:
        raise ValueError("Need at least eight records per target class")
    train, test = train_test_split(np.arange(len(records)), test_size=0.25,
                                   random_state=seed, stratify=y)
    return np.sort(train), np.sort(test)


def fit_baseline(records: list[Record], dataset_sha256: str, *, seed=2026):
    """Hold out one stratified set; fit scaling and classifier on training only."""
    if not re.fullmatch(r"[0-9a-f]{64}", dataset_sha256):
        raise ValueError("Invalid dataset fingerprint")
    train, test = split_indices(records, seed)
    X = np.array([r.features() for r in records], dtype=np.float64)
    y = np.array([r.review_flag for r in records], dtype=int)
    scaler = StandardScaler().fit(X[train])
    classifier = LogisticRegression(solver="lbfgs", max_iter=1000, random_state=seed)
    classifier.fit(scaler.transform(X[train]), y[train])
    trained = LinearModel(tuple(map(float, scaler.mean_)), tuple(map(float, scaler.scale_)),
                          tuple(map(float, classifier.coef_[0])), float(classifier.intercept_[0]),
                          dataset_sha256, seed)
    probabilities = np.array([trained.score(records[i].features()) for i in test])
    reference = classifier.predict_proba(scaler.transform(X[test]))[:, 1]
    if not np.allclose(probabilities, reference, rtol=0, atol=1e-12):
        raise RuntimeError("Portable model failed probability reproduction")
    dummy = float(y[train].mean())
    report = {"schema_version": 1, "synthetic_only": True, "dataset_sha256": dataset_sha256,
              "split_seed": seed, "test_fraction": 0.25,
              "train_rows": len(train), "test_rows": len(test),
              "train_ids": [records[i].record_id for i in train],
              "test_ids": [records[i].record_id for i in test],
              "train_flag_rate": dummy, "decision_threshold": 0.5,
              "logistic": classification_metrics(y[test], probabilities),
              "prevalence_baseline": classification_metrics(y[test], np.full(len(test), dummy))}
    predictions = [{"record_id": records[i].record_id, "cohort": records[i].cohort,
                    "review_flag": int(y[i]), "score": float(prob),
                    "predicted_flag": int(prob >= 0.5)} for i, prob in zip(test, probabilities)]
    return trained, report, predictions


def draw_evaluation(report, path):
    from PIL import Image, ImageDraw, ImageFont
    image = Image.new("RGB", (900, 480), "#142130")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default
    draw.text((30, 20), "EXPLAINMED | SYNTHETIC BASELINE", fill="#72d9c1", font=font(size=18))
    draw.text((30, 53), f"Held-out evaluation · {report['test_rows']} fictional records",
              fill="#f3f7fa", font=font(size=25))
    draw.text((30, 100), "Logistic regression", fill="#72d9c1", font=font(size=17))
    draw.text((260, 100), "Training prevalence baseline", fill="#a1bdf7", font=font(size=17))
    for i, (key, label) in enumerate((("accuracy", "Accuracy (higher)"), ("roc_auc", "ROC AUC (higher)"),
                                       ("brier", "Brier loss (lower)"))):
        y = 145 + i*100
        draw.text((30,y), label, fill="#e3ebf4", font=font(size=19))
        for j, (name, color) in enumerate((("logistic","#72d9c1"),("prevalence_baseline","#a1bdf7"))):
            val = report[name][key]
            top = y+30+j*25
            draw.rectangle((190,top,810,top+17),fill="#304155")
            if val > 0:
                draw.rectangle((190,top,190+round(620*val),top+17),fill=color)
            draw.text((819,top-2), f"{val:.3f}", fill="#e3ebf4", font=font(size=15))
    draw.text((30,450), "All bars on 0 to 1 scale. Synthetic results are not clinical performance.",
              fill="#b5c5d4", font=font(size=14))
    image.save(path, optimize=True)


def export_baseline(dataset: str | Path, destination: str | Path, *, seed=2026):
    data = verify_dataset(dataset)
    records = read_records(Path(dataset)/"records.csv")
    model, report, predictions = fit_baseline(records, data["sha256"], seed=seed)
    out = Path(destination)
    out.mkdir(parents=True, exist_ok=False)
    for name, payload in (("model.json", model.to_dict()), ("evaluation.json", report)):
        (out/name).write_text(json.dumps(payload, indent=2, sort_keys=True)+"\n", encoding="utf-8")
    with (out/"predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(predictions[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(predictions)
    draw_evaluation(report, out/"evaluation.png")
    return report
