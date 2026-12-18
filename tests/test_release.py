import hashlib
import json
import subprocess
from pathlib import Path
import zipfile

import pytest
from scripts.release_source import MANIFEST, VERSION, allowed, audit_links, build_archive, verify_archive


def test_release_reproducible_and_tamper_detected(tmp_path):
    root = tmp_path / "source"
    root.mkdir()
    (root / "VERSION").write_text(VERSION + "\n")
    (root / "README.md").write_text("Fictional data. [Version](VERSION)\n")
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "add", "README.md", "VERSION"], check=True)
    a = tmp_path / "one"
    b = tmp_path / "two"
    first = build_archive(root, a, decode_video=False)
    second = build_archive(root, b, decode_video=False)
    assert first == second
    archive = a / f"ExplainMed-{VERSION}-source.zip"
    assert verify_archive(archive)["source_files"] == 2
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == first["archive_sha256"]
    assert first["local_guide_links"] == 1
    invalid = tmp_path / "tampered.zip"
    with zipfile.ZipFile(archive) as original, zipfile.ZipFile(invalid, "w") as edited:
        for name in original.namelist():
            edited.writestr(name, b"changed" if name == "README.md" else original.read(name))
    with pytest.raises(ValueError, match="digest mismatch"):
        verify_archive(invalid)


@pytest.mark.parametrize("path", ["../README.md", "/etc/passwd", "docs/../README.md",
                                  "docs/.env", "docs/secret.key", "artifacts/data.csv", "tests/__pycache__/x.pyc"])
def test_release_path_rejected(path):
    assert not allowed(path)


def test_archive_rejects_traversal(tmp_path):
    path = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(MANIFEST, "{}")
        z.writestr("../escape", "no")
    with pytest.raises(ValueError, match="Unsafe"):
        verify_archive(path)


def test_untracked_doc_link_rejected(tmp_path):
    (tmp_path / "README.md").write_text("[Missing](missing.md)")
    with pytest.raises(ValueError, match="Missing or untracked"):
        audit_links(tmp_path, ["README.md"])
