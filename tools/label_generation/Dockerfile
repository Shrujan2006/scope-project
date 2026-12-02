# Pinned test-runner image for ground-truth label generation.
#
# Day 1:  1) resolve the base image digest:
#            docker pull python:3.11-slim
#            docker inspect --format '{{index .RepoDigests 0}}' python:3.11-slim
#         2) put that digest below, build, then record the resulting image digest in
#            configs/protocol.yaml (data.label_container_digest) and in data/manifest.json.
#         3) replace the unpinned tool list with exact versions (pip freeze) once chosen.
#
# The per-repository dependencies are installed by the label script at run time, because every
# research repository has its own requirements; those installs must also be recorded.
ARG BASE_IMAGE=python:3.11-slim@sha256:TODO_PIN_DIGEST
FROM ${BASE_IMAGE}

RUN pip install --no-cache-dir pytest pytest-xdist pytest-cov coverage

WORKDIR /work
