import csv
import json
import hashlib

import pytest

from explainmed.dataset import (generate, encode, export_dataset, read_records,
                                summarize, verify_dataset, HEADER, MAX_ROWS)
from explainmed.__main__ import main


def test_seeded_generation_and_distribution():
    a = generate(42, 1000)
    assert a == generate(42, 1000)
    assert a != generate(43, 1000)
    assert len({r.record_id for r in a}) == 1000
    assert 0.2 < summarize(a)["flag_rate"] < 0.8
    assert all(-5 <= x <= 5 for r in a for x in r.features())
    assert set(r.cohort for r in a) == {"alpha", "beta"}


@pytest.mark.parametrize("seed,rows", [(True, 100), (2**31, 100), (1, 79), (1, MAX_ROWS+1), (1, True)])
def test_generator_rejects_invalid_bounds(seed, rows):
    with pytest.raises(ValueError):
        generate(seed, rows)


def test_export_roundtrip_and_provenance(tmp_path):
    a, b = tmp_path/"a", tmp_path/"b"
    info = export_dataset(a, seed=-10, rows=80)
    assert info == export_dataset(b, seed=-10, rows=80)
    assert (a/"records.csv").read_bytes() == (b/"records.csv").read_bytes()
    assert read_records(a/"records.csv") == generate(-10, 80)
    assert info["sha256"] == hashlib.sha256((a/"records.csv").read_bytes()).hexdigest()
    assert verify_dataset(a) == info
    with pytest.raises(FileExistsError):
        export_dataset(a, seed=-10, rows=80)


@pytest.mark.parametrize("row", [
    ["BAD","alpha","1","2","0","0","1"],
    ["SYN-000001","other","1","2","0","0","1"],
    ["SYN-000001","alpha","nan","2","0","0","1"],
    ["SYN-000001","alpha","inf","2","0","0","1"],
    ["SYN-000001","alpha","6","2","0","0","1"],
    ["SYN-000001","alpha","1","2","0","0","2"],
    ["SYN-000001","alpha","1","2","0","0","1","extra"],
])
def test_invalid_rows(row, tmp_path):
    path = tmp_path/"bad.csv"
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(HEADER)
        writer.writerow(row)
    with pytest.raises(ValueError):
        read_records(path)


def test_duplicate_and_empty_records(tmp_path):
    record = encode(generate(1, 80)).decode().splitlines()[1]
    p = tmp_path/"bad.csv"
    p.write_text(",".join(HEADER)+"\n"+record+"\n"+record+"\n")
    with pytest.raises(ValueError, match="Duplicate"):
        read_records(p)
    p.write_text(",".join(HEADER)+"\n")
    with pytest.raises(ValueError, match="empty"):
        read_records(p)


def test_detect_tamper(tmp_path):
    root = tmp_path/"dataset"
    export_dataset(root, seed=42, rows=80)
    path = root/"records.csv"
    lines = path.read_text().splitlines()
    lines[1] = lines[1][:-1] + str(1-int(lines[1][-1]))
    path.write_text("\n".join(lines)+"\n")
    with pytest.raises(ValueError, match="provenance"):
        verify_dataset(root)


def test_cli_and_summary(tmp_path, capsys):
    root = tmp_path/"data"
    assert main(["generate", "--seed","42","--rows","80","--output",str(root)]) == 0
    generated = json.loads(capsys.readouterr().out)
    assert main(["inspect",str(root/"records.csv")]) == 0
    assert json.loads(capsys.readouterr().out) == generated["summary"]
    assert main(["verify",str(root)]) == 0
    assert json.loads(capsys.readouterr().out) == generated
