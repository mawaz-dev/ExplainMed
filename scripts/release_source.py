"""Audit documentation/media and assemble/check a deterministic source archive."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import stat
import subprocess
from urllib.parse import unquote, urlsplit
import zipfile

VERSION = "1.0.0"
MANIFEST = "RELEASE-MANIFEST.json"
TOP_LEVEL = {".gitignore", ".dockerignore", "Dockerfile", "README.md",
             "requirements.txt", "requirements-dev.txt", "VERSION"}
PREFIXES = (".github/workflows/", "data/example/", "docs/", "explainmed/", "scripts/", "tests/")
MAX_BYTES = 12_000_000
LINK = re.compile(r"!?\[[^\]\n]*\]\(([^\s)]+)\)")


def digest(content):
    return hashlib.sha256(content).hexdigest()


def allowed(path):
    p = PurePosixPath(path)
    return (bool(path) and not p.is_absolute() and p.as_posix() == path
            and "\\" not in path and not any(x in (".", "..", "__pycache__", ".git", ".venv", "artifacts") for x in p.parts)
            and not any(x.startswith(".") and x not in (".github", ".gitignore", ".dockerignore") for x in p.parts)
            and not p.name.endswith((".pyc", ".pyo", ".pem", ".key", ".env"))
            and (path in TOP_LEVEL or path.startswith(PREFIXES)))


def tracked_files(root):
    raw = subprocess.check_output(["git", "-C", str(root), "ls-files", "-z"])
    paths = sorted(raw.decode("utf-8").rstrip("\0").split("\0"))
    if not paths or any(not allowed(x) for x in paths):
        raise ValueError("Unexpected tracked path in release scope")
    return paths


def read_source(root, path):
    file = root / path
    if (file.is_symlink() or not file.is_file() or not file.resolve().is_relative_to(root.resolve())
            or file.stat().st_size > MAX_BYTES):
        raise ValueError("Unsafe or oversized source file: " + path)
    return file.read_bytes()


def audit_links(root, paths):
    known = set(paths)
    count = 0
    for name in paths:
        if not name.endswith(".md"):
            continue
        source = read_source(root, name).decode("utf-8")
        source = re.sub(r"(?ms)^\s*```[^\n]*\n.*?^\s*```\s*$", "", source)
        for target in LINK.findall(source):
            u = urlsplit(target)
            if u.scheme or u.netloc or not u.path:
                continue
            actual = (root / Path(name).parent / unquote(u.path)).resolve()
            if not actual.is_relative_to(root.resolve()) or actual.relative_to(root.resolve()).as_posix() not in known:
                raise ValueError(f"Missing or untracked local guide link: {name} -> {target}")
            count += 1
    return count


def audit_media(root, paths, *, decode_video=True):
    from PIL import Image
    images = videos = 0
    for name in paths:
        if not name.startswith("docs/media/"):
            continue
        p = root / name
        if p.suffix.lower() in (".png", ".jpg", ".jpeg"):
            with Image.open(p) as im:
                im.verify()
            with Image.open(p) as im:
                im.load()
                if min(im.size) < 100:
                    raise ValueError("Media too small: " + name)
            images += 1
        elif p.suffix.lower() in (".mp4", ".webm"):
            if decode_video:
                metadata = json.loads(subprocess.check_output(
                    ["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type",
                     "-of", "json", str(p)]))
                if (float(metadata["format"]["duration"]) <= 0
                        or not any(s["codec_type"] == "video" for s in metadata["streams"])):
                    raise ValueError("Missing playable video: " + name)
                subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-i", str(p), "-f", "null", "-"],
                               check=True)
            videos += 1
    return {"images": images, "videos": videos, "video_decoded": decode_video}


def info(name):
    entry = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    entry.create_system = 3
    entry.external_attr = (stat.S_IFREG | 0o644) << 16
    entry.compress_type = zipfile.ZIP_DEFLATED
    return entry


def build_archive(root, output, *, decode_video=True):
    root, output = Path(root).resolve(), Path(output)
    paths = tracked_files(root)
    if read_source(root, "VERSION").decode().strip() != VERSION:
        raise ValueError("Version mismatch")
    files = {p: read_source(root, p) for p in paths}
    links = audit_links(root, paths)
    media = audit_media(root, paths, decode_video=decode_video)
    manifest = {"version": VERSION, "synthetic_only": True,
                "files": {p: {"bytes": len(data), "sha256": digest(data)} for p, data in files.items()}}
    output.mkdir(parents=True, exist_ok=False)
    archive = output / f"ExplainMed-{VERSION}-source.zip"
    encoded = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for path, payload in sorted({**files, MANIFEST: encoded}.items()):
            z.writestr(info(path), payload, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    result = verify_archive(archive)
    checksum = digest(archive.read_bytes())
    (output / (archive.name + ".sha256")).write_text(f"{checksum}  {archive.name}\n", encoding="ascii")
    audit = {**result, "local_guide_links": links, **media, "archive_sha256": checksum}
    (output / "release-audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    return audit


def verify_archive(archive):
    with zipfile.ZipFile(archive) as z:
        entries = z.infolist()
        names = [e.filename for e in entries]
        if (len(names) != len(set(names)) or MANIFEST not in names
                or any(e.is_dir() or e.file_size > MAX_BYTES or stat.S_ISLNK(e.external_attr >> 16)
                       or (e.filename != MANIFEST and not allowed(e.filename)) for e in entries)
                or sum(e.file_size for e in entries) > 100_000_000):
            raise ValueError("Unsafe archive inventory")
        manifest = json.loads(z.read(MANIFEST))
        if (manifest.get("synthetic_only") is not True or manifest.get("version") != VERSION
                or set(manifest["files"]) != set(names) - {MANIFEST}):
            raise ValueError("Invalid release manifest")
        for name in manifest["files"]:
            data = z.read(name)
            if manifest["files"][name] != {"bytes": len(data), "sha256": digest(data)}:
                raise ValueError("Archive digest mismatch: " + name)
        if z.read("VERSION").decode().strip() != VERSION:
            raise ValueError("Archive version mismatch")
    return {"version": VERSION, "source_files": len(names) - 1, "verified": True, "synthetic_only": True}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build")
    build.add_argument("--root", default=".")
    build.add_argument("--output", required=True)
    verify = sub.add_parser("verify")
    verify.add_argument("archive")
    args = p.parse_args()
    result = build_archive(args.root, args.output) if args.command == "build" else verify_archive(args.archive)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
