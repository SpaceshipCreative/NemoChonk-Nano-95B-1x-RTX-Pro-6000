#!/usr/bin/env bash
# Production launcher for mistralai/NemoChonk-Nano-95B-A7B-Preview on 1x RTX PRO 6000 Blackwell (sm_120a).
# Preserves 100% native checkpoint weights (BF16 dense + packed MXFP4 routed experts, FP8 DS-MLA KV cache).
set -euo pipefail

CONTAINER_NAME="${CONTAINER_NAME:-nemochonk-vllm}"
IMAGE="${IMAGE:-nemochonk-vllm:sm120-unified3}"
MODEL_DIR="${MODEL_DIR:-/opt/models/NemoChonk-Preview}"
CACHE_DIR="${CACHE_DIR:-/opt/nemochonk/cache}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-mistralai/NemoChonk-Nano-95B-A7B-Preview}"

# Bind address/port on the host (override HOST=127.0.0.1 or a private LAN/tailnet IP as needed)
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-30000}"

# Serving capacity defaults (tested on 96 GiB RTX PRO 6000 Blackwell Max-Q @ 280 W)
# Note: 0.82 (~77.9 GiB) leaves ~15 GiB headroom for co-resident embed/rerank/decision models
# and still allocates 15.93 GiB KV cache (~2.27M tokens, 8.65x concurrency at 262K).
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
# Zero-Plane is kept OFF by default in unified3 because Opt3 CCCL + ll_bf16 wins on c4..c32 and pf65k
VLLM_MOET_ZPLANE_BF16="${VLLM_MOET_ZPLANE_BF16:-0}"
VLLM_MOET_ZPLANE_BF16_HEAD="${VLLM_MOET_ZPLANE_BF16_HEAD:-0}"
# Opt3 SM120a kernels
NEMO_SM120_MXFP4_GEMV="${NEMO_SM120_MXFP4_GEMV:-1}"
NEMO_SM120_LMHEAD_OPT="${NEMO_SM120_LMHEAD_OPT:-1}"
NEMO_SM120_LL_BF16_LINEAR="${NEMO_SM120_LL_BF16_LINEAR:-1}"

if [[ ! -d "${MODEL_DIR}" ]]; then
  echo "ERROR: MODEL_DIR does not exist: ${MODEL_DIR}" >&2
  exit 1
fi

mkdir -p "${CACHE_DIR}/vllm" "${CACHE_DIR}/triton" "${CACHE_DIR}/inductor"

if docker container inspect "${CONTAINER_NAME}" >/dev/null 2>&1; then
  echo "Removing existing container ${CONTAINER_NAME}..."
  docker rm -f "${CONTAINER_NAME}" >/dev/null
fi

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
  -e "VLLM_MOET_ZPLANE_BF16_HEAD=${VLLM_MOET_ZPLANE_BF16_HEAD}" \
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
  if ! docker ps -q -f "name=^/${CONTAINER_NAME}$" | grep -q .; then
    echo "ERROR: ${CONTAINER_NAME} exited before becoming healthy." >&2
    docker logs --tail 80 "${CONTAINER_NAME}" >&2
    exit 1
  fi
  sleep 2
done

echo "ERROR: Timed out waiting for /health" >&2
docker logs --tail 60 "${CONTAINER_NAME}" >&2
exit 1
