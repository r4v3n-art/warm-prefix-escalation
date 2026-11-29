#!/usr/bin/env bash
set -euo pipefail
# Official ARM64 Python 3.11 image. This is not the historical verifier image.
ref=docker.io/library/python@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1
if ! docker image inspect "$ref" >/dev/null 2>&1; then
  docker pull --platform linux/arm64 "$ref" >&2
fi
test "$(docker image inspect --format '{{.Os}}/{{.Architecture}}' "$ref")" = linux/arm64
docker image inspect --format '{{.Id}}' "$ref"
