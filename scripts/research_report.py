"""Render auditable synthetic research results from a verified experiment bundle."""
import argparse
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from explainmed.registry import canonical, read_manifest, verify_run
from explainmed.validation import strict_json


def require(condition, message):
    if not condition:
        raise ValueError("Inconsistent research bundle: " + message)


def close(a, b):
    return math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)


def summarize_run(directory):
    """Verify exact replay first; reconcile partitions and metrics across reports."""
    root = Path(directory)
    verification = verify_run(root, replay=True)
    manifest = read_manifest(root)
    spec = manifest["spec"]
    reports = {name: strict_json((root / path).read_text(encoding="utf-8")) for name, path in {
        "baseline": "baseline/evaluation.json", "calibration": "calibration/calibration.json",
        "comparison": "comparison/comparison.json", "cohorts": "cohorts/cohorts.json",
        "shift": "shift/shift.json", "explanation": "explanation/explanation.json",
        "counterfactual": "counterfactual/counterfactual.json"}.items()}
    baseline, calibration, comparison, cohorts, shift, explanation, cf = (
        reports[k] for k in ("baseline", "calibration", "comparison", "cohorts", "shift",
                             "explanation", "counterfactual"))
    for name in ("baseline", "calibration", "comparison", "cohorts", "shift", "counterfactual"):
        r = reports[name]
        require(r["synthetic_only"] is True and r["dataset_sha256"] == spec["dataset_sha256"]
                and r["split_seed"] == spec["split_seed"], name + " provenance")
    train, test = set(baseline["train_ids"]), set(baseline["test_ids"])
    require(not train & test and len(train) == baseline["train_rows"]
            and len(test) == baseline["test_rows"] and len(train | test) == spec["rows"], "partition")
    for r in (calibration, cohorts, shift):
        require(set(r["test_ids"]) == test and len(r["test_ids"]) == len(test), "held-out identities")
    require(comparison["training_rows"] == len(train) and comparison["excluded_held_out_rows"] == len(test)
            and comparison["fold_count"] == spec["folds"], "training-only cross-validation")
    require(explanation["record_id"] == cf["record_id"] == spec["record_id"]
            and spec["record_id"] in test, "local explanation record")
    require(close(explanation["model_score"], cf["original_score"]), "record score")
    require(sum(x["rows"] for x in cohorts["cohorts"].values()) == len(test), "cohort reconciliation")
    logistic = baseline["logistic"]
    require(close(logistic["brier"], calibration["logistic"]["brier"])
            and close(logistic["brier"], cohorts["overall"]["brier"])
            and close(logistic["roc_auc"], shift["scenarios"]["unchanged"]["metrics"]["roc_auc"]),
            "baseline metric reconciliation")
    require(sum(b["count"] for b in calibration["logistic"]["bins"]) == len(test), "calibration count")
    candidate = cf["candidate"]
    return {
        "schema_version": 1, "synthetic_only": True, "run_id": manifest["run_id"],
        "spec": spec, "verification": verification, "partition": {"train": len(train), "held_out": len(test)},
        "threshold": baseline["decision_threshold"], "held_out": {
            k: {m: baseline[k][m] for m in ("accuracy", "roc_auc", "brier")}
            for k in ("logistic", "prevalence_baseline")},
        "calibration": {"brier": calibration["logistic"]["brier"], "ece": calibration["logistic"]["ece"]},
        "training_only_cv": {name: {"fold_mean_auc": r["fold_summary"]["roc_auc"]["mean"],
                                     "fold_sample_sd_auc": r["fold_summary"]["roc_auc"]["sample_std"],
                                     "oof_auc": r["oof_metrics"]["roc_auc"]}
                             for name, r in sorted(comparison["algorithms"].items())},
        "cohorts": {name: {"rows": x["rows"], "accuracy": x["rates"]["accuracy"]}
                    for name, x in sorted(cohorts["cohorts"].items())},
        "shift": {name: {"auc": x["metrics"]["roc_auc"], "auc_delta": x["delta_from_unchanged"]["roc_auc"],
                         "flag_flip_rate": x["flag_flip_rate"]} for name, x in sorted(shift["scenarios"].items())},
        "local_explanation": {"record_id": spec["record_id"], "score": explanation["model_score"],
                              "absolute_reconstruction_error": explanation["score_absolute_error"]},
        "counterfactual": {"status": cf["status"], "target_score": cf["target_score"],
                           "candidate_score": candidate["score"] if candidate else None},
    }


def fmt(x):
    return "not estimated" if x is None else f"{x:.4f}"


def render_markdown(r):
    n = r["partition"]
    lines = ["# ExplainMed — Reproducible synthetic research report", "",
             "**Fictional data only. No patient data, diagnosis or healthcare recommendations.**", "",
             f"Run: `{r['run_id']}`", f"Dataset SHA-256: `{r['spec']['dataset_sha256']}`",
             f"Dataset seed: {r['spec']['dataset_seed']}; split seed: {r['spec']['split_seed']}; noise seed: {r['spec']['noise_seed']}.",
             f"Verified {r['verification']['artifact_count']} artifacts; exactly replayed {r['verification']['structured_artifacts_replayed']} structured outputs.",
             f"Training rows: {n['train']}; held-out rows: {n['held_out']}; fixed threshold: {r['threshold']}.", "",
             "## Held-out evaluation", "", "| Model | Accuracy | ROC AUC | Brier |", "|---|---:|---:|---:|"]
    for name, values in r["held_out"].items():
        lines.append(f"| {name} | {fmt(values['accuracy'])} | {fmt(values['roc_auc'])} | {fmt(values['brier'])} |")
    lines.extend(["", f"10-bin expected calibration error: {fmt(r['calibration']['ece'])}. Brier is lower-is-better.", "",
                  "## Training-only cross-validation", "", "| Model | Mean fold AUC | Fold sample SD | OOF AUC |", "|---|---:|---:|---:|"])
    for name, x in r["training_only_cv"].items():
        lines.append(f"| {name} | {fmt(x['fold_mean_auc'])} | {fmt(x['fold_sample_sd_auc'])} | {fmt(x['oof_auc'])} |")
    lines.extend(["", "No held-out model selection. Fold SD is descriptive, not a confidence interval.", "",
                  "## Fictional cohorts", "", "| Cohort | Rows | Accuracy | Wilson 95% interval |", "|---|---:|---:|---|"])
    for name, x in r["cohorts"].items():
        a = x["accuracy"]
        interval = f"{fmt(a['lower_95'])}–{fmt(a['upper_95'])}" if a["status"] == "estimated" else a["status"]
        lines.append(f"| {name} | {x['rows']} | {fmt(a['estimate'])} | {interval} |")
    lines.extend(["", "## Frozen-model measurement perturbations", "", "| Scenario | AUC | AUC change | Flag flip fraction |", "|---|---:|---:|---:|"])
    for name, x in r["shift"].items():
        lines.append(f"| {name} | {fmt(x['auc'])} | {x['auc_delta']:+.4f} | {fmt(x['flag_flip_rate'])} |")
    e, c = r["local_explanation"], r["counterfactual"]
    lines.extend(["", "## Exact local explanation", "",
                  f"Record {e['record_id']}: model score {fmt(e['score'])}; reconstructed score absolute error {e['absolute_reconstruction_error']:.3g}.",
                  f"Constrained model witness: {c['status']}; target score {fmt(c['target_score'])}; candidate score {fmt(c['candidate_score'])}.",
                  "", "## Limitations", "",
                  "These estimates describe a single seeded fictional simulation, not independent clinical evidence. "
                  "Cohorts are artificial groups; perturbations and local witnesses are mathematical operations, not causal effects or interventions. "
                  "Exact replay is required in a matching environment; graphical binaries are integrity-checked, not byte-replayed.",
                  ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    report = summarize_run(args.run)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    (output / "research-report.json").write_bytes(canonical(report))
    (output / "research-report.md").write_text(render_markdown(report), encoding="utf-8")


if __name__ == "__main__":
    main()
