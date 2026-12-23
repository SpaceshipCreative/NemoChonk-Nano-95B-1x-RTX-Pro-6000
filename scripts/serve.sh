#!/usr/bin/env bash
# Production launcher for mistralai/NemoChonk-Nano-95B-A7B-Preview on 1x RTX PRO 6000 Blackwell (sm_120a).
# Preserves 100% native checkpoint weights (BF16 dense + packed MXFP4 routed experts, FP8 DS-MLA KV cache).
set -euo pipefail

CONTAINER_NAME="${CONTAINER_NAME:-nemochonk-vllm}"
IMAGE="${IMAGE:-nemochonk-vllm:sm120-unified3}"
MODEL_DIR="${MODEL_DIR:-/opt/models/NemoChonk-Preview}"
CACHE_DIR="${CACHE_DIR:-/opt/nemochonk/cache}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-mistralai/NemoChonk-Nano-95B-A7B-Preview}"

# Bind address/port on the host (use an explicit private IP for remote clients; no API authentication)
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-30000}"

# Serving capacity defaults (tested on 96 GiB RTX PRO 6000 Blackwell Max-Q @ 280 W)
# Note: GPU_MEMORY_UTILIZATION is a per-instance budget, not a free-memory guarantee
# The reference run allocated 15.93 GiB KV cache (~2.27M tokens, 8.65x concurrency at 262K).
# Raise to 0.90 if NemoChonk has the GPU to itself.
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.82}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
NUM_SPECULATIVE_TOKENS="${NUM_SPECULATIVE_TOKENS:-3}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-fp8_ds_mla}"
PREFIX_MATCH_UNIT="${PREFIX_MATCH_UNIT:-64}"

# Opt-in SM120a kernel switches (all validated on raw-unified3 / v3.1)
NEMO_TP1_GRAPH_OVERLAP="${NEMO_TP1_GRAPH_OVERLAP:-1}"
NEMO_TP1_DOWN_OVERLAP="${NEMO_TP1_DOWN_OVERLAP:-1}"
NEMO_TP1_FUSED_DECODE="${NEMO_TP1_FUSED_DECODE:-1}"
NEMO_TP1_FUSED_ACT="${NEMO_TP1_FUSED_ACT:-1}"
NEMO_SM120_INDEX4="${NEMO_SM120_INDEX4:-1}"
NEMO_SM120_GATE_BF16="${NEMO_SM120_GATE_BF16:-1}"
NEMO_MTP_PR75718="${NEMO_MTP_PR75718:-1}"
VLLM_MOET_SPARSE_MQA_DRAFT_META="${VLLM_MOET_SPARSE_MQA_DRAFT_META:-1}"
VLLM_MOET_GDP_SM120="${VLLM_MOET_GDP_SM120:-1}"
# Zero-Plane is kept OFF by default in unified3 to preserve KV capacity. Global BF16 also enables the head.
VLLM_MOET_ZPLANE_BF16="${VLLM_MOET_ZPLANE_BF16:-0}"
VLLM_MOET_ZPLANE_LMHEAD="${VLLM_MOET_ZPLANE_LMHEAD:-${VLLM_MOET_ZPLANE_BF16_HEAD:-0}}"
# Opt3 SM120a kernels
NEMO_SM120_MXFP4_GEMV="${NEMO_SM120_MXFP4_GEMV:-1}"
NEMO_SM120_LMHEAD_OPT="${NEMO_SM120_LMHEAD_OPT:-1}"
NEMO_SM120_LL_BF16_LINEAR="${NEMO_SM120_LL_BF16_LINEAR:-1}"

# Never remove or stop an existing service. Explicit retirement belongs to the operator.
[[ "$CONTAINER_NAME" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || { echo 'Invalid CONTAINER_NAME' >&2; exit 2; }
if docker container inspect "$CONTAINER_NAME" >/dev/null 2>&1; then
  echo "Refusing to replace $CONTAINER_NAME. Retire it manually or choose another CONTAINER_NAME and PORT." >&2
  exit 1
fi
docker image inspect "$IMAGE" >/dev/null
python3 - "$MODEL_DIR" "$PORT" "$HOST" <<'PY'
import ipaddress
import json
from pathlib import Path
import sys

model = Path(sys.argv[1]).resolve(strict=True)
if not 1 <= int(sys.argv[2]) <= 65535:
    raise SystemExit('Invalid port')
ipaddress.IPv4Address(sys.argv[3])
for name in ['params.json', 'tekken.json', 'consolidated.safetensors.index.json']:
    path = model / name
    if not path.is_file() or not path.stat().st_size:
        raise SystemExit(f'Missing or empty checkpoint file: {path}')
index = model / 'consolidated.safetensors.index.json'
shards = set(json.loads(index.read_text())['weight_map'].values())
if not shards:
    raise SystemExit('Empty weight map')
for name in shards:
    shard = model / name
    if (Path(name).name != name or not name.endswith('.safetensors') or
            not shard.is_file() or not shard.stat().st_size):
        raise SystemExit(f'Invalid or missing checkpoint shard: {name}')
PY

mkdir -p "${CACHE_DIR}/vllm" "${CACHE_DIR}/triton" "${CACHE_DIR}/inductor"
MODEL_DIR="$(cd "$MODEL_DIR" && pwd -P)"
CACHE_DIR="$(cd "$CACHE_DIR" && pwd -P)"

docker run -d \
  --name "${CONTAINER_NAME}" \
  --restart unless-stopped \
  --gpus all \
  --ipc=host \
  --shm-size=16g \
  -p "${HOST}:${PORT}:30000" \
  -v "${MODEL_DIR}:/model:ro" \
  -v "${CACHE_DIR}/vllm:/root/.cache/vllm" \
  -v "${CACHE_DIR}/triton:/root/.triton" \
  -v "${CACHE_DIR}/inductor:/tmp/torchinductor_root" \
  -e HF_HUB_OFFLINE=1 \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e VLLM_ATTENTION_BACKEND=FLASHINFER \
  -e "NEMO_TP1_GRAPH_OVERLAP=${NEMO_TP1_GRAPH_OVERLAP}" \
  -e "NEMO_TP1_DOWN_OVERLAP=${NEMO_TP1_DOWN_OVERLAP}" \
  -e "NEMO_TP1_FUSED_DECODE=${NEMO_TP1_FUSED_DECODE}" \
  -e "NEMO_TP1_FUSED_ACT=${NEMO_TP1_FUSED_ACT}" \
  -e "NEMO_SM120_INDEX4=${NEMO_SM120_INDEX4}" \
  -e "NEMO_SM120_GATE_BF16=${NEMO_SM120_GATE_BF16}" \
  -e "NEMO_MTP_PR75718=${NEMO_MTP_PR75718}" \
  -e "VLLM_MOET_SPARSE_MQA_DRAFT_META=${VLLM_MOET_SPARSE_MQA_DRAFT_META}" \
  -e "VLLM_MOET_GDP_SM120=${VLLM_MOET_GDP_SM120}" \
  -e "VLLM_MOET_ZPLANE_BF16=${VLLM_MOET_ZPLANE_BF16}" \
  -e "VLLM_MOET_ZPLANE_LMHEAD=${VLLM_MOET_ZPLANE_LMHEAD}" \
  -e "NEMO_SM120_MXFP4_GEMV=${NEMO_SM120_MXFP4_GEMV}" \
  -e "NEMO_SM120_LMHEAD_OPT=${NEMO_SM120_LMHEAD_OPT}" \
  -e "NEMO_SM120_LL_BF16_LINEAR=${NEMO_SM120_LL_BF16_LINEAR}" \
  "${IMAGE}" \
  /model \
  --served-model-name "${SERVED_MODEL_NAME}" \
  --host 0.0.0.0 --port 30000 \
  --tokenizer-mode mistral \
  --config-format mistral \
  --load-format mistral \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --max-num-seqs "${MAX_NUM_SEQS}" \
  --kv-cache-dtype "${KV_CACHE_DTYPE}" \
  --speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${NUM_SPECULATIVE_TOKENS}}" \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --enable-auto-tool-choice \
  --tool-call-parser mistral \
  --reasoning-parser mistral \
  --enable-prompt-tokens-details \
  --enable-force-include-usage \
  --prefix-match-unit "${PREFIX_MATCH_UNIT}" \
  --enable-mamba-shared-prefix-checkpoint \
  --async-scheduling

HEALTH_HOST="${HOST}"
if [[ "${HEALTH_HOST}" == "0.0.0.0" ]]; then
  HEALTH_HOST="127.0.0.1"
fi

echo "Waiting for http://${HEALTH_HOST}:${PORT}/health ..."
t0=$(date +%s)
for _ in $(seq 1 300); do
  if curl -fsS --max-time 3 "http://${HEALTH_HOST}:${PORT}/health" >/dev/null 2>&1; then
    dt=$(( $(date +%s) - t0 ))
    echo "READY ${CONTAINER_NAME} on ${HOST}:${PORT} after ${dt}s"
    docker logs "${CONTAINER_NAME}" 2>&1 | grep -E "nemo_opt3|GPU KV cache size|Model loading took|Backends selected|MarlinExperts" | tail -20 || true
    exit 0
  fi
  if ! docker inspect --format '{{.State.Running}}' "$CONTAINER_NAME" | grep -qx true; then
    echo "ERROR: ${CONTAINER_NAME} exited before becoming healthy." >&2
    docker logs --tail 80 "${CONTAINER_NAME}" >&2
    exit 1
  fi
  sleep 2
done

echo "ERROR: Timed out waiting for /health" >&2
docker logs --tail 60 "${CONTAINER_NAME}" >&2
exit 1
