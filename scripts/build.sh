#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

TARGET="${TARGET:-final}"
case "$TARGET" in
  stock) IMAGE="${IMAGE:-nemochonk-vllm:sm120-stock}" ;;
  final) IMAGE="${IMAGE:-nemochonk-vllm:sm120-unified3}" ;;
  *) echo "TARGET must be stock or final" >&2; exit 2 ;;
esac
EXTRA_ARGS=(--target "$TARGET")

if [[ -n "${VLLM_BASE:-}" ]]; then
  EXTRA_ARGS+=(--build-arg "VLLM_BASE=${VLLM_BASE}")
fi
if [[ -n "${BASE_IMAGE:-}" ]]; then
  EXTRA_ARGS+=(--build-arg "BASE_IMAGE=${BASE_IMAGE}")
fi

echo "Building ${IMAGE} from ${REPO_ROOT}..."
docker build \
  -t "${IMAGE}" \
  "${EXTRA_ARGS[@]}" \
  "${REPO_ROOT}"

docker image inspect -f 'Built {{.RepoTags}} ({{.Id}})' "${IMAGE}"
