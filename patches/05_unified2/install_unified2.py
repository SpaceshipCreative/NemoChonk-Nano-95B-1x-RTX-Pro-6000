"""Version-locked native-weight patch atop nemochonk-vllm:ca8a384c5-raw-unified1.

Adds 4 additional ZERO-QUANTIZATION, 100%-native-weight SM120 optimizations (all env-gated):
  5. mtp.py         : PR #75718 bugfix (shortcut_in = residual.clone() when NEMO_MTP_PR75718=1)
  6. sparse_mqa.py  : VLLM_MOET_SPARSE_MQA_DRAFT_META=1 unbroken single-graph MTP drafting
  7. gdp.py/indexer : VLLM_MOET_GDP_SM120=1 native FP32-state fused rank-3 Householder SM120 GDP
                      + small-N BF16 w_decay_beta / wk_weights_proj + SM120 ll_bf16_decay_beta
  8. linear/logits  : applied by patch_vllm_zplane_bf16_sm120.py (lossless 12+4 BF16 VMM compression)

Preserves 100% of raw-unified1's native BF16 dense/head/gate + packed MXFP4 MarlinExperts.
"""
from pathlib import Path
import hashlib, py_compile, sys, sysconfig

assert __debug__
v = Path(sysconfig.get_paths()["purelib"]) / "vllm"
ml5 = v / "models/mistral/mistral_large5/nvidia"
p_mtp = ml5 / "mtp.py"
p_smqa = ml5 / "sparse_mqa.py"
p_gdp = ml5 / "gdp.py"
p_idx = ml5 / "indexer.py"

sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()

BASE_HASHES = {
    p_mtp: "bd48e3e7669e3b2c599c6c7eaab3dd7f50c047cee7c3d2b21528bcd031364a0a",
    p_smqa: "9bc98100d03c78cce65130f7db3d132e6fed52e2a4236aa3f567405b8a10705c",
    p_gdp: "24977be4a2424b624fc132f1e7075511c6245f624b87709153ddcb30928038b4",
    p_idx: "5b38829935399d7fbad341090003b0522f2d89460ff820bf199b451582fb1435",
}

# --- 5. mtp.py: PR #75718 shortcut_in clone (opt-in NEMO_MTP_PR75718=1) ---
MTP_OLD = "        shortcut_in = residual if self.has_shortcut else None\n"
MTP_NEW = (
    "        import os as _os  # [nemo-u2] PR #75718\n"
    "        shortcut_in = (\n"
    "            (residual.clone() if _os.environ.get('NEMO_MTP_PR75718', '0') == '1' else residual)\n"
    "            if self.has_shortcut else None\n"
    "        )\n"
)

# --- 6. sparse_mqa.py: unbroken draft decode metadata update ---
SMQA_CAP_OLD = (
    "    @classmethod\n"
    "    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:\n"
    "        return capability.major in (9, 10)\n"
)
SMQA_CAP_NEW = (
    "    @classmethod  # [nemo-u2] sm120 draft meta\n"
    "    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:\n"
    "        return capability.major in (9, 10, 12)\n"
)
SMQA_INIT_OLD = (
    "        self.dcp_size = vllm_config.parallel_config.decode_context_parallel_size\n"
    "        self.token_to_req_buffer = torch.empty(\n"
)
SMQA_INIT_NEW = (
    "        self.dcp_size = vllm_config.parallel_config.decode_context_parallel_size\n"
    "        import os as _os  # [nemo-u2] sm120 draft meta\n"
    "        self.supports_draft_decode_metadata_update = (\n"
    "            self.dcp_size == 1\n"
    "            and _os.environ.get('VLLM_MOET_SPARSE_MQA_DRAFT_META', '0') == '1'\n"
    "        )\n"
    "        self.token_to_req_buffer = torch.empty(\n"
)
SMQA_UPD_OLD = "    def update_block_table(\n"
SMQA_UPD_NEW = (
    "    def update_draft_decode_metadata(self, metadata: SparseMQAMetadata) -> None:  # [nemo-u2]\n"
    "        return None\n\n"
    "    def update_block_table(\n"
)

# --- 7. gdp.py: native FP32-state fused SM120 GDP + small-N BF16 w_decay_beta + SM120 ll_bf16 ---
GDP_HELPERS = '''# [nemo-u2] native SM120 FP32-state GDP
_MOET_GDP_MOD = None


def _moet_gdp_enabled() -> bool:
    import os
    return (
        os.environ.get("VLLM_MOET_GDP_SM120", "0") == "1"
        and current_platform.is_cuda()
        and current_platform.is_device_capability_family(120)
    )


def _moet_gdp_mod():
    global _MOET_GDP_MOD
    if _MOET_GDP_MOD is None:
        import os, sys
        _MOET_GDP_MOD = False
        for d in (
            os.environ.get("VLLM_MOET_NEMOCHONK_GDP_DIR", ""),
            "/opt/vllm-moet/nemochonk_sm120/gdp",
        ):
            if d and os.path.isdir(d) and d not in sys.path:
                sys.path.insert(0, d)
        try:
            import nemochonk_gdp_sm120 as _m
            _MOET_GDP_MOD = _m
        except Exception as exc:
            logger.warning("sm120 nemochonk_gdp_sm120 unavailable: %r", exc)
    return _MOET_GDP_MOD


'''

GDP_CAKE_OLD = (
    "    # Cake needs a stride-1 head dim: `gdn_decode_prep`'s update-major betas have\n"
    "    # one, the projection's head-major ones need a copy.\n"
    "    beta_updates = beta_logits.transpose(1, 2)\n"
    "    if beta_updates.stride(-1) != 1:\n"
    "        beta_updates = beta_updates.contiguous()\n"
    "    cake_gated_delta_product_mtp(\n"
)
GDP_CAKE_NEW = (
    "    if _moet_gdp_enabled():  # [nemo-u2]\n"
    "        _gm = _moet_gdp_mod()\n"
    "        if _gm:\n"
    "            _gm.sm120_gdp_decode_mtp(\n"
    "                q.reshape(batch, width, num_heads, key_dim),\n"
    "                k.transpose(1, 2).reshape(batch, width, num_householder, num_heads, key_dim),\n"
    "                v.transpose(1, 2).reshape(batch, width, num_householder, num_heads, value_dim),\n"
    "                ssm_state,\n"
    "                read_slots,\n"
    "                a_log,\n"
    "                decay.reshape(batch, width, num_heads),\n"
    "                dt_bias,\n"
    "                beta_logits.transpose(1, 2).reshape(batch, width, num_householder, num_heads),\n"
    "                ssm_state_indices=snapshot_slots,\n"
    "                disable_state_update=False,\n"
    "                output=output.view(batch, width, num_heads, value_dim),\n"
    "                decay_lower_bound=decay_lower_bound,\n"
    "            )\n"
    "            return\n"
    + GDP_CAKE_OLD
)

GDP_SUP_OLD = (
    "        _, ssm_dtype = self.get_state_dtype()\n"
    "        return (\n"
    "            _HAS_CAKE_GDP\n"
)
GDP_SUP_NEW = (
    "        _, ssm_dtype = self.get_state_dtype()\n"
    "        if _moet_gdp_enabled() and _moet_gdp_mod():  # [nemo-u2]\n"
    "            return (\n"
    "                ssm_dtype == torch.float32\n"
    "                and self.head_k_dim == 128\n"
    "                and self.head_v_dim == 64\n"
    "                and self.local_k_heads == self.local_v_heads\n"
    "                and self.num_householder == 3\n"
    "                and num_tokens >= 1\n"
    "            )\n"
    "        return (\n"
    "            _HAS_CAKE_GDP\n"
)

GDP_PREP_OLD = (
    "        if get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE:\n"
    "            return False\n"
)
GDP_PREP_NEW = (
    "        if _moet_gdp_enabled():  # [nemo-u2]\n"
    "            return False\n"
    + GDP_PREP_OLD
)

GDP_LL_OLD = (
    "            and (\n"
    "                current_platform.is_device_capability((9, 0))\n"
    "                or current_platform.is_device_capability_family(100)\n"
    "            )\n"
)
GDP_LL_NEW = (
    "            and (\n"
    "                current_platform.is_device_capability((9, 0))\n"
    "                or current_platform.is_device_capability_family(100)\n"
    "                or (current_platform.is_device_capability((12, 0)) and _moet_gdp_enabled())\n"
    "            )\n"
)

GDP_DB_OLD = (
    "        decay_beta, _ = self.w_decay_beta(hidden_states)\n"
    "        return decay_beta\n"
)
GDP_DB_NEW = (
    "        if _moet_gdp_enabled() and hidden_states.dtype == torch.bfloat16 and 1 <= hidden_states.shape[0] <= 4 and not isinstance(self.w_decay_beta, BaseLayerWithLoRA):  # [nemo-u2]\n"
    "            _gm = _moet_gdp_mod()\n"
    "            if _gm and isinstance(self.w_decay_beta.weight, torch.Tensor) and self.w_decay_beta.weight.dtype == torch.bfloat16:\n"
    "                return _gm.sm120_bf16_small_n_gemv(hidden_states, self.w_decay_beta.weight)\n"
    + GDP_DB_OLD
)

# --- 7b. indexer.py: native BF16 small-N wk_weights_proj GEMV ---
IDX_HELPER = '''# [nemo-u2] native BF16 small-N wk_weights_proj GEMV
_MOET_IDX_GDP_MOD = None


def _moet_idx_gemv_mod():
    global _MOET_IDX_GDP_MOD
    if _MOET_IDX_GDP_MOD is None:
        import os, sys
        from vllm.platforms import current_platform
        _MOET_IDX_GDP_MOD = False
        if (
            os.environ.get("VLLM_MOET_GDP_SM120", "0") == "1"
            and current_platform.is_cuda()
            and current_platform.is_device_capability_family(120)
        ):
            for d in (
                os.environ.get("VLLM_MOET_NEMOCHONK_GDP_DIR", ""),
                "/opt/vllm-moet/nemochonk_sm120/gdp",
            ):
                if d and os.path.isdir(d) and d not in sys.path:
                    sys.path.insert(0, d)
            try:
                import nemochonk_gdp_sm120 as _m
                _MOET_IDX_GDP_MOD = _m
            except Exception:
                _MOET_IDX_GDP_MOD = False
    return _MOET_IDX_GDP_MOD


'''
IDX_WK_OLD = "        kw, _ = self.wk_weights_proj(hidden_states)\n"
IDX_WK_NEW = (
    "        _gm = _moet_idx_gemv_mod()  # [nemo-u2]\n"
    "        if _gm and hidden_states.dtype == torch.bfloat16 and hidden_states.ndim == 2 and 1 <= hidden_states.shape[0] <= 16 and isinstance(self.wk_weights_proj.weight, torch.Tensor) and self.wk_weights_proj.weight.dtype == torch.bfloat16:\n"
    "            kw = _gm.sm120_bf16_small_n_gemv(hidden_states, self.wk_weights_proj.weight)\n"
    "        else:\n"
    "            kw, _ = self.wk_weights_proj(hidden_states)\n"
)


def replace_once(path: Path, old: str, new: str) -> None:
    txt = path.read_text()
    assert txt.count(old) == 1, f"{path.name}: expected 1 match for {old[:60]!r}, got {txt.count(old)}"
    path.write_text(txt.replace(old, new, 1))


if "--check" not in sys.argv:
    for p, expected in BASE_HASHES.items():
        actual = sha(p)
        assert actual == expected, f"{p.name}: expected {expected}, got {actual}"
    replace_once(p_mtp, MTP_OLD, MTP_NEW)
    replace_once(p_smqa, SMQA_CAP_OLD, SMQA_CAP_NEW)
    replace_once(p_smqa, SMQA_INIT_OLD, SMQA_INIT_NEW)
    replace_once(p_smqa, SMQA_UPD_OLD, SMQA_UPD_NEW)
    replace_once(p_gdp, "def gated_delta_net_decode_fp32_state(\n", GDP_HELPERS + "def gated_delta_net_decode_fp32_state(\n")
    replace_once(p_gdp, GDP_CAKE_OLD, GDP_CAKE_NEW)
    replace_once(p_gdp, GDP_SUP_OLD, GDP_SUP_NEW)
    replace_once(p_gdp, GDP_PREP_OLD, GDP_PREP_NEW)
    replace_once(p_gdp, GDP_LL_OLD, GDP_LL_NEW)
    replace_once(p_gdp, GDP_DB_OLD, GDP_DB_NEW)
    replace_once(p_idx, "class MistralLarge5Indexer(nn.Module):\n", IDX_HELPER + "class MistralLarge5Indexer(nn.Module):\n")
    replace_once(p_idx, IDX_WK_OLD, IDX_WK_NEW)

# Verify markers & syntax
assert p_mtp.read_text().count("NEMO_MTP_PR75718") == 1
assert p_smqa.read_text().count("VLLM_MOET_SPARSE_MQA_DRAFT_META") == 1
assert p_gdp.read_text().count("_moet_gdp_enabled") >= 5
assert p_idx.read_text().count("_moet_idx_gemv_mod") >= 2
assert p_idx.read_text().count("mark_4head(") == 1  # raw-unified1 preserved!
for p in [p_mtp, p_smqa, p_gdp, p_idx]:
    py_compile.compile(str(p), doraise=True)
    print(sha(p), p.name)
