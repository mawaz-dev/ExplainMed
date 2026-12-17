"""Exact additive local explanations of a synthetic logistic classifier."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

from explainmed.dataset import FEATURES, Record, read_records, verify_dataset
from explainmed.model import LinearModel, load_model, sigmoid, split_indices


def explain_record(model: LinearModel, record: Record) -> dict:
    """Decompose one logit relative to the training-mean feature profile."""
    values = record.features()
    expected_logit = model.logit(values)
    terms, contributions = [], []
    for feature, value, center, scale, coefficient in zip(
            FEATURES, values, model.mean, model.scale, model.coefficients):
        standardized = (value - center) / scale
        contribution = coefficient * standardized
        contributions.append(contribution)
        running = model.intercept + math.fsum(contributions)
        terms.append({"feature": feature, "value": value, "training_mean": center,
                      "training_scale": scale, "standardized_value": standardized,
                      "coefficient": coefficient, "logit_contribution": contribution,
                      "running_logit": running, "running_score": sigmoid(running)})
    reconstructed = model.intercept + math.fsum(contributions)
    actual_score = model.score(values)
    replay_score = sigmoid(reconstructed)
    error = abs(reconstructed - expected_logit)
    if not math.isclose(reconstructed, expected_logit, rel_tol=1e-12, abs_tol=1e-12):
        raise RuntimeError("Explanation failed logit fidelity")
    if not math.isclose(replay_score, actual_score, rel_tol=0, abs_tol=1e-12):
        raise RuntimeError("Explanation failed probability fidelity")
    return {
        "schema_version": 1, "synthetic_only": True, "method": "exact_linear_logit_decomposition",
        "dataset_sha256": model.dataset_sha256, "split_seed": model.split_seed,
        "record_id": record.record_id, "cohort": record.cohort,
        "review_flag": record.review_flag, "reference": "training_mean_feature_profile",
        "reference_logit": model.intercept, "reference_score": sigmoid(model.intercept),
        "terms": terms, "model_logit": expected_logit,
        "reconstructed_logit": reconstructed, "logit_absolute_error": error,
        "model_score": actual_score, "reconstructed_score": replay_score,
        "score_absolute_error": abs(replay_score - actual_score),
        "predicted_flag": int(actual_score >= 0.5), "decision_threshold": 0.5,
    }


def verified_explanation(dataset: str | Path, model_file: str | Path, record_id: str):
    source = verify_dataset(dataset)
    model_path = Path(model_file)
    model = load_model(model_path)
    if model.dataset_sha256 != source["sha256"]:
        raise ValueError("Model and dataset provenance differ")
    records = read_records(Path(dataset)/"records.csv")
    _, test = split_indices(records, model.split_seed)
    for i in test:
        if records[i].record_id == record_id:
            result = explain_record(model, records[i])
            result["partition"] = "held_out"
            result["model_sha256"] = hashlib.sha256(model_path.read_bytes()).hexdigest()
            return result
    raise ValueError("Record ID must belong to the model's reconstructed held-out split")


def draw_explanation(report: dict, output: Path):
    """Render actual contributions and their progressive score reconstruction."""
    from PIL import Image, ImageDraw, ImageFont

    terms = report["terms"]
    scale = max([abs(t["logit_contribution"]) for t in terms] + [1e-9])
    teal, orange = "#72d9c1", "#ffa980"
    font = ImageFont.load_default

    def frame(revealed: int):
        image = Image.new("RGB", (960, 540), "#142130")
        d = ImageDraw.Draw(image)
        def text(x,y,label,size=16,color="#e3ebf4"):
            d.text((x,y), label, fill=color, font=font(size=size))
        text(30,20,"EXPLAINMED | EXACT LOCAL EXPLANATION",18,teal)
        text(30,51,f"Fictional held-out record {report['record_id']}",25)
        current = report["reference_score"] if revealed == 0 else terms[revealed-1]["running_score"]
        text(30,100,"Reference score (training means)",16,"#a7bacb")
        text(30,124,f"{report['reference_score']:.4f}",26)
        text(350,100,f"Reconstructed score ({revealed}/4 features)",16,"#a7bacb")
        text(350,124,f"{current:.4f}",26)
        text(688,100,"Full model score",16,"#a7bacb")
        text(688,124,f"{report['model_score']:.4f}",26)
        text(30,180,"Feature / simulated value",16,"#a7bacb")
        text(345,180,"Decreases logit",16,orange)
        text(627,180,"Increases logit",16,teal)
        center=570
        d.line((center,209,center,452),fill="#7890a5",width=2)
        for i,t in enumerate(terms):
            y=212+i*62
            text(30,y,t["feature"],18)
            text(30,y+24,f"x = {t['value']:+.3f}",14,"#a7bacb")
            d.rectangle((330,y+8,810,y+28),fill="#304155")
            if i < revealed:
                val=t["logit_contribution"]
                length=round(235*abs(val)/scale)
                if length:
                    left,right = (center,center+length) if val>=0 else (center-length,center)
                    d.rectangle((left,y+8,right,y+28),fill=teal if val>=0 else orange)
                text(822,y+7,f"{val:+.3f}",16)
            else:
                text(822,y+7,"pending",15,"#a7bacb")
        text(30,480,"Signed terms use LOG-ODDS units; probability is obtained by applying sigmoid.",14)
        text(30,505,"Fictional signals only. This is model arithmetic, not a medical or causal explanation.",14,"#a7bacb")
        return image

    frames=[frame(i) for i in range(len(terms)+1)]
    frames[-1].save(output/"explanation.png", optimize=True)
    frames[0].save(output/"explanation.gif", save_all=True, append_images=frames[1:],
                   duration=[1250,1000,1000,1000,2000], loop=0, optimize=True, disposal=2)


def export_explanation(dataset, model_file, record_id, destination):
    report = verified_explanation(dataset, model_file, record_id)
    output = Path(destination)
    output.mkdir(parents=True, exist_ok=False)
    (output/"explanation.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    with (output/"contributions.csv").open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(report["terms"][0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(report["terms"])
    draw_explanation(report,output)
    return report


def audit_explanation(dataset, model_file, report_file):
    path=Path(report_file)
    if path.stat().st_size>32_768:
        raise ValueError("Explanation report exceeds size limit")
    try:
        report=json.loads(path.read_text(encoding="utf-8"))
        identifier=report["record_id"]
    except (TypeError,KeyError,ValueError) as exc:
        raise ValueError("Invalid explanation report") from exc
    if type(identifier) is not str:
        raise ValueError("Invalid explanation record ID")
    expected=verified_explanation(dataset,model_file,identifier)
    if report!=expected:
        raise ValueError("Explanation report differs from recomputed model arithmetic")
    return {"status":"verified","record_id":identifier,"model_sha256":expected["model_sha256"],
            "logit_absolute_error":expected["logit_absolute_error"],
            "score_absolute_error":expected["score_absolute_error"]}
