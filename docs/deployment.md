# Local container deployment

Docker uses a minimal Python 3.12 image, pinned direct ML dependencies,
the checked-in 120-row synthetic example, and an unprivileged UID 10001.
The build context excludes repository history, generated artifacts and
unrelated workspace data. Transitive dependencies and the base tag are
not yet digest-locked, so this is not a bitwise image reproduction.

Follow the Docker commands in the [README](../README.md). The normal
Python dashboard still listens only on loopback. The dedicated container
entry point must listen inside its bridge network to support port
publication. Use precisely `-p 127.0.0.1:8765:8765` on a trusted machine;
do not attach unrelated containers to the network or publish all
interfaces. This is not an authenticated multi-user service.

The container has a health check for the synthetic summary. The
independent standard-library smoke client verifies assets, held-out
counts, explanation fidelity and rejected requests. Inspect health with
`docker inspect --format '{{.State.Health.Status}}' explainmed`.
Stop with Ctrl+C or `docker stop explainmed`. The container workflow
builds, starts, checks the HTTP contract, verifies non-root execution
and checks the example dataset; logs are collected even on failure.
