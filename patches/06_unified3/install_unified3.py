"""Version-locked installer for nemochonk-vllm:ca8a384c5-raw-unified3 (v3.1).

Installs nemo_opt3.py inside vllm/model_executor/layers/nemo_opt3.py (zero circular imports!)
with module-level hoisted imports & cached env flags (zero per-call import/os.environ overhead)
and installs surgical env-gated hooks (all OFF by default!) in:
  - vllm/models/mistral/mistral_large5/nvidia/moe.py           (NEMO_SM120_MXFP4_GEMV)
  - vllm/model_executor/layers/logits_processor.py             (NEMO_SM120_LMHEAD_OPT, BF16 + FP32 head_dtype!)
  - vllm/model_executor/layers/linear.py                       (NEMO_SM120_LL_BF16_LINEAR)
  - vllm/model_executor/warmup/kernel_warmup.py                (warmup ll_bf16 extra BF16 shapes)
"""
from pathlib import Path
import hashlib, importlib.util, py_compile, shutil

VLLM = Path(importlib.util.find_spec("vllm").origin).parent
STAGE = Path("/tmp/u3_stage")

EXPECTED_HASHES = {
    "models/mistral/mistral_large5/nvidia/moe.py": "87c1d316f00c153dba420e634e68e6e8752170001b03cf5ff896acc4c7151468",
    "model_executor/layers/logits_processor.py": "6674811e6d979b9a44f63c196a0dc0f07b1f9b3fae2e61a4f13960d0bb537049",
    "model_executor/layers/linear.py": "263694de11a49b713a9b87e72d791da6fedd1afa8ec57845a95beae831bd0b97",
    "model_executor/warmup/kernel_warmup.py": "2622eebbb85ca5738f016b8ed28f817e82e51e3a205b57c031074ff2c54ed1eb",
}


def assert_hash(rel: str) -> Path:
    p = VLLM / rel
    got = hashlib.sha256(p.read_bytes()).hexdigest()
    exp = EXPECTED_HASHES[rel]
    assert got == exp, f"{rel}: expected {exp}, got {got}"
    return p


def replace_once(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    cnt = text.count(old)
    assert cnt == 1, f"{path}: expected 1 occurrence, got {cnt} for:\n{old[:140]}"
    path.write_text(text.replace(old, new, 1))


def main() -> None:
    for rel in EXPECTED_HASHES:
        assert_hash(rel)

    # 1. Install nemo_opt3.py inside vllm/model_executor/layers/ (zero circular imports!)
    dst_opt3 = VLLM / "model_executor/layers/nemo_opt3.py"
    shutil.copy2(STAGE / "nemo_opt3.py", dst_opt3)
    py_compile.compile(str(dst_opt3), doraise=True)

    # 2. Hook moe.py (module-level import, zero per-call import overhead!)
    moe_p = VLLM / "models/mistral/mistral_large5/nvidia/moe.py"
    replace_once(
        moe_p,
        "from vllm.triton_utils import tl, triton\n",
        "from vllm.triton_utils import tl, triton\n"
        "from vllm.model_executor.layers import nemo_opt3 as _nemo_opt3\n",
    )
    replace_once(
        moe_p,
        "        from . import nemo_fullgraph\n"
        "        self._nemo_side = nemo_fullgraph.setup(vllm_config, config)\n",
        "        from . import nemo_fullgraph\n"
        "        self._nemo_side = nemo_fullgraph.setup(vllm_config, config)\n"
        "        if _nemo_opt3.MXFP4_GEMV_ON and torch.cuda.is_available():\n"
        "            _nemo_opt3.ensure_moe_scratch(torch.device('cuda', torch.cuda.current_device()))\n",
    )
    replace_once(
        moe_p,
        "                            main.wait_event(ev_down)\n"
        "                            routed_output = self.experts(routed_input, router_logits)\n",
        "                            main.wait_event(ev_down)\n"
        "                            routed_output = _nemo_opt3.try_mxfp4_moe_forward(self.experts, routed_input, router_logits) if _nemo_opt3.MXFP4_GEMV_ON else None\n"
        "                            if routed_output is None:\n"
        "                                routed_output = self.experts(routed_input, router_logits)\n",
    )
    replace_once(
        moe_p,
        "        routed_output = self.experts(routed_input, router_logits)\n"
        "        if scatter is not None:\n",
        "        routed_output = _nemo_opt3.try_mxfp4_moe_forward(self.experts, routed_input, router_logits) if _nemo_opt3.MXFP4_GEMV_ON else None\n"
        "        if routed_output is None:\n"
        "            routed_output = self.experts(routed_input, router_logits)\n"
        "        if scatter is not None:\n",
    )
    py_compile.compile(str(moe_p), doraise=True)

    # 3. Hook logits_processor.py (module-level import!)
    lp_p = VLLM / "model_executor/layers/logits_processor.py"
    replace_once(
        lp_p,
        "def _moet_zplane_head_requested() -> bool:\n",
        "from vllm.model_executor.layers import nemo_opt3 as _nemo_opt3\n\n"
        "def _moet_zplane_head_requested() -> bool:\n",
    )
    replace_once(
        lp_p,
        "        _zp_logits = _moet_zplane_try_apply_head(self, lm_head, hidden_states, embedding_bias)  # [vllm-moet] sm_120 Zero-Plane 12+4 BF16 linear\n"
        "        if _zp_logits is not None:\n"
        "            return _zp_logits\n",
        "        _zp_logits = _moet_zplane_try_apply_head(self, lm_head, hidden_states, embedding_bias)  # [vllm-moet] sm_120 Zero-Plane 12+4 BF16 linear\n"
        "        if _zp_logits is not None:\n"
        "            return _zp_logits\n"
        "        if _nemo_opt3.LMHEAD_OPT_ON:\n"
        "            _opt3_logits = _nemo_opt3.try_lmhead_opt(self, lm_head, hidden_states, embedding_bias)\n"
        "            if _opt3_logits is not None:\n"
        "                return _opt3_logits\n",
    )
    py_compile.compile(str(lp_p), doraise=True)

    # 4. Hook linear.py (module-level import + single-bool short-circuit!)
    lin_p = VLLM / "model_executor/layers/linear.py"
    replace_once(
        lin_p,
        "class UnquantizedLinearMethod(LinearMethodBase):\n",
        "from vllm.model_executor.layers import nemo_opt3 as _nemo_opt3\n\n"
        "class UnquantizedLinearMethod(LinearMethodBase):\n",
    )
    replace_once(
        lin_p,
        "        _zp_out = _moet_zplane_try_apply(layer, x, bias)  # [vllm-moet] sm_120 Zero-Plane 12+4 BF16 linear\n"
        "        if _zp_out is not None:\n"
        "            return _zp_out\n",
        "        _zp_out = _moet_zplane_try_apply(layer, x, bias)  # [vllm-moet] sm_120 Zero-Plane 12+4 BF16 linear\n"
        "        if _zp_out is not None:\n"
        "            return _zp_out\n"
        "        if _nemo_opt3.LL_BF16_LINEAR_ON:\n"
        "            _ll_out = _nemo_opt3.try_ll_bf16_linear(x, layer.weight, bias)\n"
        "            if _ll_out is not None:\n"
        "                return _ll_out\n",
    )
    py_compile.compile(str(lin_p), doraise=True)

    # 5. Hook kernel_warmup.py so ll_bf16 extra BF16 shapes warmup BEFORE CUDA graph capture!
    kw_p = VLLM / "model_executor/warmup/kernel_warmup.py"
    replace_once(
        kw_p,
        "    ll_bf16_gemm_kernel.warmup(\n"
        "        shapes=shapes,\n"
        "        m_values=_LL_BF16_WARMUP_M_RANGE,\n"
        "    )\n",
        "    ll_bf16_gemm_kernel.warmup(\n"
        "        shapes=shapes,\n"
        "        m_values=_LL_BF16_WARMUP_M_RANGE,\n"
        "    )\n"
        "    from vllm.model_executor.layers import nemo_opt3 as _nemo_opt3\n"
        "    _bf16_shapes = _nemo_opt3.ll_bf16_extra_warmup_shapes()\n"
        "    if _bf16_shapes:\n"
        "        logger.info_once('Warming up ll_bf16 BF16 linear kernels for shapes: %s.', _bf16_shapes)\n"
        "        ll_bf16_gemm_kernel.warmup(\n"
        "            shapes=_bf16_shapes,\n"
        "            m_values=(1, 2, 3, 4, 5, 6, 7, 8),\n"
        "            output_dtype=torch.bfloat16,\n"
        "        )\n",
    )
    py_compile.compile(str(kw_p), doraise=True)

    print("INSTALL_UNIFIED3_V31_OK", flush=True)


if __name__ == "__main__":
    main()
