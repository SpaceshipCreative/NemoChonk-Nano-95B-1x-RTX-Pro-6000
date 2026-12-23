# syntax=docker/dockerfile:1
# Reproducible SM120a (RTX PRO 6000 Blackwell) build for mistralai/NemoChonk-Nano-95B-A7B-Preview.
# Preserves 100% native checkpoint weights (BF16 dense/head/gate + packed MXFP4 routed experts).
#
# Standard full build from pinned upstream vLLM nightly + ca8a384c5 wheel:
#   docker build -t nemochonk-vllm:sm120-unified3 .
#
# Fast rebuild reusing an already-built ca8a384c5 base image:
#   docker build --build-arg VLLM_BASE=nemochonk-vllm:ca8a384c5 -t nemochonk-vllm:sm120-unified3 .

ARG BASE_IMAGE=vllm/vllm-openai:nightly-bbeefbde4d0914d96e92674cce4458e0bcce4b22
ARG VLLM_BASE=vllm-base

FROM ${BASE_IMAGE} AS vllm-base

RUN python3 -m pip install --no-cache-dir --upgrade --pre \
      --extra-index-url https://wheels.vllm.ai/ca8a384c54e9f6dd680e9c79d8026667dd28de05/cu132 \
      "vllm==0.36.0rc1.dev386+gca8a384c5" \
      "mistral-common[image]==2.0.0rc1" \
    && python3 -c "import vllm, mistral_common, humming; from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa import MistralSparseMQABackend; print('VERIFIED:', vllm.__version__, 'mistral_common:', mistral_common.__version__)"

FROM ${VLLM_BASE} AS stock
# Check the fast (local VLLM_BASE) path as well as a fresh install.
RUN python3 -c "from importlib.metadata import version; assert version('vllm') == '0.36.0rc1.dev386+gca8a384c5' and version('mistral-common') == '2.0.0rc1'"

FROM stock AS final

ENV TORCH_EXTENSIONS_DIR=/opt/vllm-moet/torch_extensions \
    VLLM_MOET_VMM_COMPRESS_SO=/opt/vllm-moet/dsv41_sm120/moe_l2/libvmm_comp_alloc_sm120.so \
    VLLM_MOET_ZPLANE_SO=/opt/vllm-moet/sm120_zplane/libzplane_bf16_sm120.so \
    VLLM_MOET_VMM_DIR=/opt/vllm-moet/dsv41_sm120/moe_l2 \
    VLLM_MOET_ZPLANE_DIR=/opt/vllm-moet/sm120_zplane \
    VLLM_MOET_NEMOCHONK_GDP_DIR=/opt/vllm-moet/nemochonk_sm120/gdp \
    NEMO_SM120_OPT3_SO=/opt/vllm-moet/nemochonk_sm120/opt3/libsm120_opt3.so

# --- 1. Native SM120 / SM120a C & CUDA Kernels (compiled from source) ---
RUN mkdir -p \
      /opt/vllm-moet/dsv41_sm120/moe_l2 \
      /opt/vllm-moet/sm120_zplane \
      /opt/vllm-moet/nemochonk_sm120/gdp \
      /opt/vllm-moet/nemochonk_sm120/opt3 \
      /opt/vllm-moet/torch_extensions

COPY kernels/vmm_l2/ /opt/vllm-moet/dsv41_sm120/moe_l2/
RUN gcc -O2 -Wall -Wextra -shared -fPIC \
      /opt/vllm-moet/dsv41_sm120/moe_l2/vmm_comp_alloc_sm120.c \
      -ldl -pthread \
      -o /opt/vllm-moet/dsv41_sm120/moe_l2/libvmm_comp_alloc_sm120.so

COPY kernels/zplane/ /opt/vllm-moet/sm120_zplane/
RUN /usr/local/cuda/bin/nvcc -O3 -std=c++17 \
      -gencode=arch=compute_120,code=sm_120 \
      -shared -Xcompiler -fPIC \
      /opt/vllm-moet/sm120_zplane/zplane_bf16_sm120.cu \
      -o /opt/vllm-moet/sm120_zplane/libzplane_bf16_sm120.so

COPY kernels/gdp/ /opt/vllm-moet/nemochonk_sm120/gdp/
RUN TORCH_CUDA_ARCH_LIST="12.0a" python3 -c \
      "import sys; sys.path.insert(0, '/opt/vllm-moet/nemochonk_sm120/gdp'); import nemochonk_gdp_sm120 as g; ext = g._ext(); print('BUILT GDP EXT:', ext.__file__)"

COPY kernels/opt3/sm120_opt3_kernels.cu /opt/vllm-moet/nemochonk_sm120/opt3/sm120_opt3_kernels.cu
RUN /usr/local/cuda/bin/nvcc -shared -Xcompiler -fPIC \
      -O3 -std=c++20 -gencode=arch=compute_120a,code=sm_120a \
      -lineinfo --ptxas-options=-v \
      /opt/vllm-moet/nemochonk_sm120/opt3/sm120_opt3_kernels.cu \
      -o /opt/vllm-moet/nemochonk_sm120/opt3/libsm120_opt3.so

# --- 2. Sequential guarded Native-Weight vLLM Patches ---
# Stage 1: Native BF16 dense weights + packed MXFP4 routed weights (no extra quantization)
COPY patches/01_native_bf16/retain_bf16.py /opt/nemo_native/retain_bf16.py
RUN python3 /opt/nemo_native/retain_bf16.py \
    && python3 -m compileall -q /usr/local/lib/python3.14/dist-packages/vllm/models/mistral/mistral_large5

# Stage 2: Opt-in TP1 shared/routed CUDA-graph overlap
COPY patches/02_fullgraph/patch.py patches/02_fullgraph/nemo_fullgraph.py /opt/nemo_native/fullgraph/
RUN cd /opt/nemo_native/fullgraph && python3 patch.py

# Stage 3: Fused decode activation hook + restrict overlap capture sizes to (1, 2, 4, 8)
COPY patches/03_combo_narrow/install.py patches/03_combo_narrow/nemo_fused.py /opt/nemo_native/combo1/
RUN cd /opt/nemo_native/combo1 \
    && python3 install.py \
    && python3 install.py --check
COPY patches/03_combo_narrow/restrict.py /opt/nemo_native/narrow/restrict.py
RUN python3 /opt/nemo_native/narrow/restrict.py \
    && python3 /opt/nemo_native/narrow/restrict.py --check

# Stage 4 (unified1): int64-safe fused clamped ReLU^2, 4-head DSA indexer, down-proj overlap, BF16 gate
COPY patches/04_unified1/nemo_fused.py patches/04_unified1/nemo_index4.py patches/04_unified1/install_unified.py /opt/nemo_native/unified1/
RUN python3 /opt/nemo_native/unified1/install_unified.py \
    && python3 /opt/nemo_native/unified1/install_unified.py --check

# Stage 5 (unified2): MTP PR#75718, sparse MQA draft metadata, SM120 GDP kernel, opt-in Z-Plane hooks
COPY patches/05_unified2/install_unified2.py /opt/nemo_native/unified2/install_unified2.py
RUN VLLM_ROOT=$(python3 -c "import os, vllm; print(os.path.dirname(vllm.__file__))") \
    && python3 /opt/nemo_native/unified2/install_unified2.py \
    && python3 /opt/nemo_native/unified2/install_unified2.py --check \
    && python3 /opt/vllm-moet/sm120_zplane/patch_vllm_zplane_bf16_sm120.py --root "$VLLM_ROOT" \
    && python3 /opt/vllm-moet/sm120_zplane/patch_vllm_zplane_bf16_sm120.py --root "$VLLM_ROOT" --check \
    && python3 /opt/nemo_native/unified1/install_unified.py --check

# Stage 6 (unified3 / v3.1): Opt3 SM120a MXFP4 MoE GEMV, CCCL lm_head GEMV, CuTe-DSL ll_bf16 linear
COPY patches/06_unified3/nemo_opt3.py patches/06_unified3/install_unified3.py /tmp/u3_stage/
RUN python3 /tmp/u3_stage/install_unified3.py \
    && rm -rf /tmp/u3_stage \
    && python3 -c "import ctypes, os; ctypes.CDLL(os.environ['NEMO_SM120_OPT3_SO']); ctypes.CDLL(os.environ['VLLM_MOET_ZPLANE_SO']); ctypes.CDLL(os.environ['VLLM_MOET_VMM_COMPRESS_SO']); from vllm.model_executor.layers import nemo_opt3; print('UNIFIED3_VERIFIED:', nemo_opt3.__file__)"

LABEL nemo.candidate="raw-unified3" \
      nemo.arch="sm_120a" \
      nemo.weights="native-bf16-mxfp4"
