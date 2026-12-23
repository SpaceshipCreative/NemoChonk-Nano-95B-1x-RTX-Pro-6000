"""Version-locked opt-in patch for Marlin W4A16, only inside an eligible ML5 side-stream capture."""
from pathlib import Path
import hashlib,sysconfig,sys,py_compile
assert __debug__
v=Path(sysconfig.get_paths()['purelib'])/'vllm';moe=v/'models/mistral/mistral_large5/nvidia';expert=v/'model_executor/layers/fused_moe/experts/marlin_moe.py';source=Path(__file__).with_name('nemo_fused.py')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
control='ad3f50ae198b910047bf4551f7acc443fcca31f0fa0b887e0710e1998874d67b'
fg_control='dac3c25ef927e94983647b3efe5b1f011e04bddb29fcfae3bbd26aab54a32308'
assert sha(source)=='ea247f53a986fd9871c72dfff8cb7b5875952d107955a7d70325a37a0b9c8ff3'
assert sha(expert.parent.parent/'activation.py')=='39f7b4f9ea092fa322596663915fa5c496b37b6c2eed8c9d2d139aa3148ec9a5'
install=moe/'nemo_fused.py';helper=moe/'nemo_fullgraph.py'
# Do not change any dispatch unless explicitly enabled. Keep activation linked to an actual eligible ML5 capture.
start='        super().activation(activation, output, input, **kwargs)'
hook='''        if (getattr(self, 'activation_config', None) is not None
                and not torch.compiler.is_compiling() and input.is_cuda
                and input.ndim == 2 and input.shape[0] in (10, 20, 40, 80, 160)
                and activation == MoEActivation.CLAMPED_RELU2_NO_MUL):
            from vllm.models.mistral.mistral_large5.nvidia import nemo_fullgraph as _fg
            if _fg._fusing.get() == input.shape[0] and torch.cuda.is_current_stream_capturing():
                from vllm.models.mistral.mistral_large5.nvidia import nemo_fused as _act
                if _act.eligible(self, activation, kwargs) and _act.run(output, input):
                    return
'''
trig='                    routed_output = self._nemo_routed(router_input, down_proj_input, None, None)'
wrapped='''                    with nemo_fullgraph.capture_activation(ffn_input.shape[0]):
    '''+trig
extra='''
from contextlib import contextmanager
from contextvars import ContextVar
_fusing = ContextVar('ml5_moe_capture_rows', default=None)
_FUSE = os.getenv('NEMO_TP1_FUSED_DECODE', '0') == '1'
@contextmanager
def capture_activation(n):
    token=_fusing.set(10*n if _FUSE and n in SIZES else None)
    try:
        yield
    finally:
        _fusing.reset(token)
'''
# Insert in the eligible path only, after the original branch predicate. Do not widen any fallback.
mp=moe/'moe.py'
if '--check' not in sys.argv and not install.exists():
    assert sha(mp)==control and sha(helper)==fg_control
    assert sha(expert)=='c2e0b1095e400afea40a3406e3be01f44722803fcbff4578ced124559fd7e19e'
    assert not install.exists() and expert.read_text().count(start)==1 and mp.read_text().count(trig)==1
    install.write_bytes(source.read_bytes());expert.write_text(expert.read_text().replace(start,hook+start));mp.write_text(mp.read_text().replace(trig,wrapped));helper.write_text(helper.read_text()+extra)
assert sha(install)==sha(source) and helper.read_text().endswith(extra)
assert expert.read_text().count(hook+start)==1 and mp.read_text().count(wrapped)==1
for p in [mp,helper,install,expert]:
    py_compile.compile(str(p),doraise=True);print(p.name,sha(p))
