import json
from pathlib import Path
import pytest
from explainmed.dataset import export_dataset
from explainmed.registry import (ARTIFACTS,register_experiment,verify_run,run_id,experiment_spec)
from explainmed.__main__ import main


@pytest.fixture
def registered(tmp_path):
    data=tmp_path/"data"
    export_dataset(data,seed=42,rows=120)
    root=tmp_path/"registry"
    result=register_experiment(data,root,folds=3)
    return data,root,result


def test_registry_identity_and_replay(registered):
    data,root,result=registered
    bundle=Path(result["directory"])
    assert result["artifact_count"]==len(ARTIFACTS)
    assert result["run_id"]==run_id(experiment_spec(data,folds=3))
    verified=verify_run(bundle,replay=True)
    assert verified["replayed"] is True
    assert verified["structured_artifacts_replayed"]==sum(p.endswith((".json",".csv")) for p in ARTIFACTS)
    with pytest.raises(FileExistsError):
        register_experiment(data,root,folds=3)


def test_tampered_extra_and_symlink_rejected(registered,tmp_path):
    _,_,result=registered
    bundle=Path(result["directory"])
    report=bundle/"baseline/evaluation.json"
    original=report.read_bytes()
    report.write_bytes(original+b" ")
    with pytest.raises(ValueError,match="integrity"):
        verify_run(bundle)
    report.write_bytes(original)
    extra=bundle/"unexpected.txt"
    extra.write_text("extra")
    with pytest.raises(ValueError,match="inventory"):
        verify_run(bundle)
    extra.unlink()
    target=tmp_path/"outside"
    target.write_bytes(original)
    report.unlink();report.symlink_to(target)
    with pytest.raises(ValueError,match="Symlink"):
        verify_run(bundle)


def test_failed_registration_leaves_no_run(tmp_path):
    data=tmp_path/"data"
    export_dataset(data,seed=42,rows=120)
    root=tmp_path/"registry"
    with pytest.raises(ValueError,match="held-out"):
        register_experiment(data,root,record_id="SYN-999999")
    assert not root.exists()
    # Invalid dataset bytes must fail rather than producing a run.
    (data/"records.csv").write_text("bad")
    with pytest.raises(ValueError):
        register_experiment(data,root)
    assert not root.exists()


def test_cli_verify_and_manifest_identity(registered,capsys):
    _,_,result=registered
    bundle=Path(result["directory"])
    assert main(["verify-run",str(bundle)])==0
    assert json.loads(capsys.readouterr().out)["status"]=="verified"
    manifest=bundle/"run.json"
    payload=json.loads(manifest.read_text())
    payload["spec"]["noise_seed"]=124
    manifest.write_text(json.dumps(payload))
    with pytest.raises(ValueError,match="identity"):
        verify_run(bundle)
