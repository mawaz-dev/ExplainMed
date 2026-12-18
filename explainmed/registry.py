"""Content-addressed reproducible registry for synthetic research experiments."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import shutil
import tempfile

from explainmed.dataset import read_records, verify_dataset
from explainmed.validation import strict_json
from explainmed.model import export_baseline, load_model, split_indices
from explainmed.explanation import export_explanation, audit_explanation
from explainmed.calibration import export_calibration
from explainmed.comparison import export_comparison
from explainmed.cohorts import export_cohorts
from explainmed.shift import export_shift
from explainmed.counterfactual import export_counterfactual

ARTIFACTS=frozenset({
    "dataset/dataset.json","dataset/records.csv",
    "baseline/model.json","baseline/evaluation.json","baseline/predictions.csv","baseline/evaluation.png",
    "explanation/explanation.json","explanation/contributions.csv","explanation/explanation.png","explanation/explanation.gif",
    "calibration/calibration.json","calibration/calibration.png",
    "comparison/comparison.json","comparison/oof-predictions.csv","comparison/comparison.png",
    "cohorts/cohorts.json","cohorts/cohorts.png",
    "shift/shift.json","shift/paired-scores.csv","shift/shift.png",
    "counterfactual/counterfactual.json","counterfactual/counterfactual.png",
})
MAX_ARTIFACT_BYTES=12_000_000
MANIFEST="run.json"


def canonical(payload):
    return (json.dumps(payload,sort_keys=True,indent=2,allow_nan=False)+"\n").encode("utf-8")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def digest_file(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Not a regular registry file: {path.name}")
    size=path.stat().st_size
    if size>MAX_ARTIFACT_BYTES:
        raise ValueError(f"Registry file exceeds size limit: {path.name}")
    data=path.read_bytes()
    if len(data)!=size:
        raise ValueError(f"Registry file changed during read: {path.name}")
    return {"bytes":size,"sha256":sha256(data)}


def runtime_fingerprint():
    root=Path(__file__).resolve().parent
    sources={p.name:sha256(p.read_bytes()) for p in sorted(root.glob("*.py"))}
    packages={name:importlib.metadata.version(name) for name in
              ("numpy","scikit-learn","scipy","Pillow","joblib","threadpoolctl")}
    return {"python":platform.python_version(),"system":platform.system(),
            "machine":platform.machine(),"packages":packages,"source_sha256":sha256(canonical(sources))}


def experiment_spec(dataset,*,seed=2026,noise_seed=123,folds=5,record_id=None):
    if type(noise_seed) is not int or not 0<=noise_seed<2**32:
        raise ValueError("Noise seed must be an unsigned 32-bit integer")
    if type(folds) is not int or not 2<=folds<=10:
        raise ValueError("Fold count must be in [2,10]")
    data=verify_dataset(dataset)
    records=read_records(Path(dataset)/"records.csv")
    _,test=split_indices(records,seed)
    ids=[records[i].record_id for i in test]
    if record_id is None:
        record_id=ids[0]
    if record_id not in ids:
        raise ValueError("Registry record must be held-out")
    return {"schema_version":1,"synthetic_only":True,"dataset_sha256":data["sha256"],
            "dataset_seed":data["seed"],"rows":data["summary"]["rows"],"split_seed":seed,
            "noise_seed":noise_seed,"folds":folds,"record_id":record_id,
            "runtime":runtime_fingerprint()}


def run_id(spec):
    return "run-"+sha256(canonical(spec))


def inventory(root):
    root=Path(root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Registry run must be a regular directory")
    actual=set()
    allowed_dirs={str(Path(path).parent) for path in ARTIFACTS}
    for p in root.rglob("*"):
        rel=p.relative_to(root).as_posix()
        if p.is_symlink():
            raise ValueError("Symlinks are not allowed in a registry run")
        if p.is_dir():
            if rel not in allowed_dirs:
                raise ValueError(f"Unexpected registry directory: {rel}")
        elif p.is_file():
            if rel!=MANIFEST:
                actual.add(rel)
        else:
            raise ValueError("Unexpected filesystem object")
    if actual!=ARTIFACTS:
        raise ValueError("Registry artifact inventory differs from the expected set")
    return {p:digest_file(root/p) for p in sorted(ARTIFACTS)}


def build_bundle(source,root,spec):
    root=Path(root)
    data=root/"dataset"
    data.mkdir()
    for name in ("records.csv","dataset.json"):
        shutil.copyfile(Path(source)/name,data/name)
    copied=verify_dataset(data)
    if copied["sha256"]!=spec["dataset_sha256"]:
        raise ValueError("Dataset changed during registry creation")
    seed=spec["split_seed"]
    export_baseline(data,root/"baseline",seed=seed)
    export_explanation(data,root/"baseline/model.json",spec["record_id"],root/"explanation")
    export_calibration(data,root/"calibration",seed=seed)
    export_comparison(data,root/"comparison",seed=seed,folds=spec["folds"])
    export_cohorts(data,root/"cohorts",seed=seed)
    export_shift(data,root/"shift",seed=seed,noise_seed=spec["noise_seed"])
    export_counterfactual(data,spec["record_id"],root/"counterfactual",seed=seed)
    return inventory(root)


def register_experiment(dataset,registry,*,seed=2026,noise_seed=123,folds=5,record_id=None):
    spec=experiment_spec(dataset,seed=seed,noise_seed=noise_seed,folds=folds,record_id=record_id)
    identifier=run_id(spec)
    registry=Path(registry)
    registry.mkdir(parents=True,exist_ok=True)
    target=registry/identifier
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"Run already exists: {identifier}")
    # Lock cooperating registry writers; temporary staging avoids incomplete runs.
    lock=registry/(identifier+".lock")
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    os.close(fd)
    try:
        with tempfile.TemporaryDirectory(prefix=".staging-",dir=registry) as temp:
            stage=Path(temp)/identifier
            stage.mkdir()
            artifacts=build_bundle(dataset,stage,spec)
            manifest={"schema_version":1,"run_id":identifier,"spec":spec,"artifacts":artifacts}
            (stage/MANIFEST).write_bytes(canonical(manifest))
            # Never publish an incomplete or unverified run.
            verify_run(stage)
            if target.exists() or target.is_symlink():
                raise FileExistsError(f"Run already exists: {identifier}")
            stage.rename(target)
    finally:
        lock.unlink()
    return {"status":"registered","run_id":identifier,"directory":str(target),
            "artifact_count":len(artifacts),"dataset_sha256":spec["dataset_sha256"]}


def read_manifest(root):
    path=Path(root)/MANIFEST
    if path.is_symlink() or not path.is_file() or path.stat().st_size>128_000:
        raise ValueError("Invalid registry manifest file")
    try:
        m=strict_json(path.read_text(encoding="utf-8"))
        spec=m["spec"]
        expected_keys={"schema_version","synthetic_only","dataset_sha256","dataset_seed",
                       "rows","split_seed","noise_seed","folds","record_id","runtime"}
        if (type(m) is not dict or set(m)!={"schema_version","run_id","spec","artifacts"}
                or type(m["schema_version"]) is not int or m["schema_version"]!=1 or type(spec) is not dict or set(spec)!=expected_keys
                or type(spec["schema_version"]) is not int or spec["schema_version"]!=1 or spec["synthetic_only"] is not True
                or type(spec["dataset_sha256"]) is not str
                or not re.fullmatch(r"[0-9a-f]{64}",spec["dataset_sha256"])
                or type(spec["dataset_seed"]) is not int or not -(2**31)<=spec["dataset_seed"]<2**31
                or type(spec["rows"]) is not int or not 80<=spec["rows"]<=20000
                or type(spec["split_seed"]) is not int or not 0<=spec["split_seed"]<2**32
                or type(spec["noise_seed"]) is not int or not 0<=spec["noise_seed"]<2**32
                or type(spec["folds"]) is not int or not 2<=spec["folds"]<=10
                or type(spec["record_id"]) is not str or not re.fullmatch(r"SYN-[0-9]{6}",spec["record_id"])
                or type(spec["runtime"]) is not dict or m["run_id"]!=run_id(spec)
                or Path(root).name!=m["run_id"]):
            raise ValueError("Invalid registry manifest schema or run identity")
        if type(m["artifacts"]) is not dict or set(m["artifacts"])!=ARTIFACTS:
            raise ValueError("Invalid manifest artifact list")
        return m
    except (KeyError,TypeError,OverflowError) as exc:
        raise ValueError("Invalid registry manifest") from exc


def verify_run(directory,*,replay=False):
    root=Path(directory)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Registry run must be a regular directory")
    manifest=read_manifest(root)
    spec=manifest["spec"]
    if inventory(root)!=manifest["artifacts"]:
        raise ValueError("Registry artifact integrity check failed")
    info=verify_dataset(root/"dataset")
    model=load_model(root/"baseline/model.json")
    if (spec["dataset_sha256"]!=info["sha256"] or spec["dataset_seed"]!=info["seed"]
            or spec["rows"]!=info["summary"]["rows"] or model.dataset_sha256!=info["sha256"]
            or model.split_seed!=spec["split_seed"]):
        raise ValueError("Registry provenance mismatch")
    explanation=audit_explanation(root/"dataset",root/"baseline/model.json",root/"explanation/explanation.json")
    if explanation["record_id"]!=spec["record_id"]:
        raise ValueError("Registry explanation record mismatch")
    result={"status":"verified","run_id":manifest["run_id"],"artifact_count":len(ARTIFACTS),
            "replayed":False,"scope":"file integrity, dataset/model provenance, explanation audit"}
    if replay:
        if runtime_fingerprint()!=spec["runtime"]:
            raise ValueError("Replay requires matching source, package versions and recorded runtime")
        with tempfile.TemporaryDirectory(prefix="explainmed-replay-") as temp:
            reproduced=build_bundle(root/"dataset",Path(temp),spec)
            # Structured outputs are exact. Rendered images have integrity hashes
            # but are not required to be byte-identical across rendering builds.
            structured=[p for p in ARTIFACTS if p.endswith((".csv",".json"))]
            failures=[p for p in structured if reproduced[p]!=manifest["artifacts"][p]]
            if failures:
                raise ValueError("Structured replay differs: "+", ".join(sorted(failures)))
        result.update(replayed=True,structured_artifacts_replayed=len(structured),
                      scope="integrity, provenance and exact structured-output replay")
    return result
