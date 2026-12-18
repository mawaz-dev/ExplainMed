# Source release guide — 1.0.0

The release is an audited source-code archive for learning and research.
Clone the main branch, install the Python 3.12 requirements, and install
FFmpeg and FFprobe for media decoding. Build using the README command.
Choose a new output directory for each build. The ZIP includes a
RELEASE-MANIFEST.json inventory containing the size and SHA-256 of every
included file, plus a separate checksum and release-audit.json produced
alongside the ZIP. A checksum proves integrity relative to a known
digest, not the identity of an author.

The build includes only allowed tracked paths. It rejects unexpected
files, path traversal, symlinks, oversize files, invalid local guide
links, unreadable pictures and video decode failures. It does not scan
for arbitrary secrets inside otherwise permitted text; do not add
credentials or personal data to source files. External links are not
crawled. Reproducible ZIP bytes require identical source bytes and
compression runtime, and the runtime base image is not digest-locked.

Use `python scripts/release_source.py verify <archive>` before extraction.
After extracting into a fresh directory, run
`python -m pip install -r requirements-dev.txt`,
`python -m explainmed verify data/example`, and `python -m pytest -q`.
The independent release CI does this for the unpacked source. The
[deployment guide](deployment.md) documents local Docker execution;
the [registry guide](registry.md) and [report guide](research-report.md)
explain exact synthetic experiment replay. The
[dashboard walkthrough](media/dashboard-walkthrough.mp4) is actual
recorded browser evidence from a committed synthetic dataset.

The archive is distributed through the successful GitHub Actions
source-release artifact rather than a package registry. It contains no
trained clinical model, patient data, or real-world diagnostic guidance.
