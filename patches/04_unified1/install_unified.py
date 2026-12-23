"""Version-locked opt-in unified patch atop nemochonk-vllm:ca8a384c5-raw-combo8.

Installs four independent, env-gated SM120 optimizations (all OFF by default):
  1. NEMO_TP1_FUSED_ACT=1     : Bit-exact int64-safe routed clamped ReLU^2 for ALL M (prefill + decode)
  2. NEMO_SM120_INDEX4=1      : Bit-exact 4-head SM120 DSA prefill indexer (shape + ContextVar gated)
  3. NEMO_TP1_DOWN_OVERLAP=1  : Bit-exact routed_down + shared_experts overlap on side stream (m in 1,2,4,8)
  4. NEMO_SM120_GATE_BF16=1   : Opt-in SM120 GateLinear fix (native BF16 weights -> Tier 1 ll_bf16 / Tier 6 mm fp32)
Preserves NEMO_TP1_GRAPH_OVERLAP and NEMO_TP1_FUSED_DECODE from raw-combo8.
"""
from pathlib import Path
import hashlib, py_compile, sys, sysconfig

assert __debug__
v = Path(sysconfig.get_paths()["purelib"]) / "vllm"
ml5 = v / "models/mistral/mistral_large5/nvidia"
p_moe = ml5 / "moe.py"
p_fg = ml5 / "nemo_fullgraph.py"
p_fused = ml5 / "nemo_fused.py"
p_idx = ml5 / "indexer.py"
p_idx4 = ml5 / "nemo_index4.py"
p_marlin = v / "model_executor/layers/fused_moe/experts/marlin_moe.py"
p_sai = v / "model_executor/layers/sparse_attn_indexer.py"
p_gate = v / "model_executor/layers/fused_moe/router/gate_linear.py"

src_fused = Path(__file__).with_name("nemo_fused.py")
src_idx4 = Path(__file__).with_name("nemo_index4.py")
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()

# Exact raw-combo8 base hashes
BASE_HASHES = {
    p_moe: "538ade3e719e0a9289ed68f436ba17569c883a98345ce7f99bf691ad96764b87",
    p_fg: "91957687925042fc26267bedbdb7863625d6c0085dfacb01cd1cc18e20c62828",
    p_fused: "ea247f53a986fd9871c72dfff8cb7b5875952d107955a7d70325a37a0b9c8ff3",
    p_idx: "7e607d6784a8769412380b61772610e874ef118abe80db49052ed89224cf87f4",
    p_marlin: "672b257be1ef72c02e0ce39c0ccdc446d2bf3d33f2b803ae36357b5e72e0d447",
    p_sai: "89785ef42080bd4a6794bf92a474a20e8c68962386417748e42841b9aabc1985",
    p_gate: "12e8230cbd2be664037b2c1a49f414b9aeed11a63086862a6d28cf9ad6adc98c",
}

# --- 1. nemo_fullgraph.py helpers ---
FG_ADD = """
def fuse_all_enabled():
    return os.environ.get('NEMO_TP1_FUSED_ACT') == '1'

def down_overlap_enabled():
    return os.environ.get('NEMO_TP1_DOWN_OVERLAP') == '1'
"""

# --- 2. marlin_moe.py: unconditional NEMO_TP1_FUSED_ACT=1 path before decode-only path ---
MARLIN_OLD = """        if (getattr(self, 'activation_config', None) is not None
                and not torch.compiler.is_compiling() and input.is_cuda
                and input.ndim == 2 and input.shape[0] in (10, 20, 40, 80, 160)
                and activation == MoEActivation.CLAMPED_RELU2_NO_MUL):"""
MARLIN_NEW = """        if (getattr(self, 'activation_config', None) is not None
                and not torch.compiler.is_compiling() and input.is_cuda
                and input.ndim == 2 and input.shape[1] == 4096
                and activation == MoEActivation.CLAMPED_RELU2_NO_MUL):
            from vllm.models.mistral.mistral_large5.nvidia import nemo_fullgraph as _fg
            if _fg.fuse_all_enabled():
                from vllm.models.mistral.mistral_large5.nvidia import nemo_fused as _act
                if _act.eligible(self, activation, kwargs) and _act.run(output, input):
                    return
""" + MARLIN_OLD

# --- 3. moe.py: optional NEMO_TP1_DOWN_OVERLAP=1 inside eligible FULL-graph capture ---
MOE_OLD = """            if nemo_fullgraph.eligible(self._nemo_side, ffn_input, router_input, down_proj_input):
                main = torch.cuda.current_stream(ffn_input.device)
                self._nemo_side.wait_stream(main)
                try:
                    with torch.cuda.stream(self._nemo_side):
                        shared_output = self.shared_experts(ffn_input)
                    with nemo_fullgraph.capture_activation(ffn_input.shape[0]):
                        routed_output = self._nemo_routed(router_input, down_proj_input, None, None)
                finally:
                    main.wait_stream(self._nemo_side)
                return routed_output, shared_output"""

MOE_NEW = """            if nemo_fullgraph.eligible(self._nemo_side, ffn_input, router_input, down_proj_input):
                main = torch.cuda.current_stream(ffn_input.device)
                self._nemo_side.wait_stream(main)
                try:
                    if nemo_fullgraph.down_overlap_enabled():
                        ev_down = torch.cuda.Event()
                        with torch.cuda.stream(self._nemo_side):
                            routed_input, _ = self.routed_expert_down_proj(down_proj_input)
                            ev_down.record(self._nemo_side)
                            shared_output = self.shared_experts(ffn_input)
                        with nemo_fullgraph.capture_activation(ffn_input.shape[0]):
                            router_logits, _ = self.gate(router_input)
                            main.wait_event(ev_down)
                            routed_output = self.experts(routed_input, router_logits)
                            routed_output = self.routed_expert_norm(routed_output)
                            routed_output, _ = self.routed_expert_up_proj(routed_output)
                    else:
                        with torch.cuda.stream(self._nemo_side):
                            shared_output = self.shared_experts(ffn_input)
                        with nemo_fullgraph.capture_activation(ffn_input.shape[0]):
                            routed_output = self._nemo_routed(router_input, down_proj_input, None, None)
                finally:
                    main.wait_stream(self._nemo_side)
                return routed_output, shared_output"""

# --- 4. indexer.py: mark ML5 4-head context around self.indexer_op(...) ---
IDX_OLD = "            return self.indexer_op(hidden_states, q_fp8, None, weights)"
IDX_NEW = """            from . import nemo_index4
            with nemo_index4.mark_4head(self.n_heads == 4 and self.n_heads_padded == 32 and self.head_dim == 128 and self.is_fp8):
                return self.indexer_op(hidden_states, q_fp8, None, weights)"""

# --- 5. sparse_attn_indexer.py: dispatch nemo_index4 when eligible ---
SAI_OLD = """                        logits = fp8_fp4_mqa_logits(
                            (q_slice_cast[rows], q_scale_rows),
                            (k_quant_cast, k_scale_cast),
                            chunk_weights,
                            cu_seqlen_ks[rows],
                            cu_seqlen_ke[rows],
                            chunk.max_seqlen_k,
                            logits_dtype=logits_dtype,
                        )"""
SAI_NEW = """                        from vllm.models.mistral.mistral_large5.nvidia import nemo_index4 as _ni4
                        if _ni4.eligible(
                            q_slice_cast[rows],
                            q_scale_rows,
                            k_quant_cast,
                            k_scale_cast,
                            chunk_weights,
                            cu_seqlen_ks[rows],
                            cu_seqlen_ke[rows],
                            chunk.max_seqlen_k,
                            logits_dtype,
                        ):
                            logits = _ni4.run(
                                q_slice_cast[rows],
                                k_quant_cast,
                                k_scale_cast,
                                chunk_weights,
                                cu_seqlen_ks[rows],
                                cu_seqlen_ke[rows],
                                chunk.max_seqlen_k,
                            )
                        else:
                            logits = fp8_fp4_mqa_logits(
                                (q_slice_cast[rows], q_scale_rows),
                                (k_quant_cast, k_scale_cast),
                                chunk_weights,
                                cu_seqlen_ks[rows],
                                cu_seqlen_ke[rows],
                                chunk.max_seqlen_k,
                                logits_dtype=logits_dtype,
                            )"""

# --- 6. gate_linear.py: opt-in NEMO_SM120_GATE_BF16=1 enabling Tier 1 ll_bf16 + Tier 6 mm fp32 on SM120 ---
GATE_OLD_1 = """        # If fp32 compute is required and no specialized kernel is available,
        # store weights in fp32 so the fallback linear path computes in fp32.
        if force_fp32_compute and not can_use_specialized_kernels:
            params_dtype = torch.float32"""
GATE_NEW_1 = """        import os as _os
        _nemo_sm120_gate_bf16 = (
            _os.environ.get("NEMO_SM120_GATE_BF16") == "1"
            and current_platform.is_cuda()
            and current_platform.is_device_capability((12, 0))
            and not bias
            and not batch_invariant
            and out_dtype == torch.float32
        )
        # If fp32 compute is required and no specialized kernel is available,
        # store weights in fp32 so the fallback linear path computes in fp32.
        if force_fp32_compute and not can_use_specialized_kernels and not _nemo_sm120_gate_bf16:
            params_dtype = torch.float32"""

GATE_OLD_2 = """        self.allow_ll_bf16_gemm = False
        self.allow_ll_fp32w_gemm = False
        if can_use_specialized_kernels:"""
GATE_NEW_2 = """        self.allow_ll_bf16_gemm = False
        self.allow_ll_fp32w_gemm = False
        if _nemo_sm120_gate_bf16 and self.is_unquantized and self.weight.dtype == torch.bfloat16:
            from vllm.model_executor.kernels.linear.cute_dsl.ll_bf16 import (
                is_available as is_ll_bf16_gemm_available,
            )
            self.allow_ll_bf16_gemm = is_ll_bf16_gemm_available()
        if can_use_specialized_kernels:"""


def replace_once(path: Path, old: str, new: str) -> None:
    txt = path.read_text()
    assert txt.count(old) == 1, f"{path.name}: expected 1 match, got {txt.count(old)}"
    path.write_text(txt.replace(old, new, 1))


if "--check" not in sys.argv:
    for p, expected in BASE_HASHES.items():
        actual = sha(p)
        assert actual == expected, f"{p.name}: expected {expected}, got {actual}"
    assert not p_idx4.exists(), "nemo_index4.py already exists"
    p_fused.write_bytes(src_fused.read_bytes())
    p_idx4.write_bytes(src_idx4.read_bytes())
    p_fg.write_text(p_fg.read_text() + FG_ADD)
    replace_once(p_marlin, MARLIN_OLD, MARLIN_NEW)
    replace_once(p_moe, MOE_OLD, MOE_NEW)
    replace_once(p_idx, IDX_OLD, IDX_NEW)
    replace_once(p_sai, SAI_OLD, SAI_NEW)
    replace_once(p_gate, GATE_OLD_1, GATE_NEW_1)
    replace_once(p_gate, GATE_OLD_2, GATE_NEW_2)

# Verify final state
assert sha(p_fused) == sha(src_fused)
assert sha(p_idx4) == sha(src_idx4)
assert p_fg.read_text().endswith(FG_ADD)
assert p_marlin.read_text().count("fuse_all_enabled()") == 1
assert p_moe.read_text().count("down_overlap_enabled()") == 1
assert p_idx.read_text().count("mark_4head(") == 1
assert p_sai.read_text().count("_ni4.eligible(") == 1
assert p_gate.read_text().count("_nemo_sm120_gate_bf16") == 3
for p in [p_moe, p_fg, p_fused, p_idx, p_idx4, p_marlin, p_sai, p_gate]:
    py_compile.compile(str(p), doraise=True)
    print(sha(p), p.name)
