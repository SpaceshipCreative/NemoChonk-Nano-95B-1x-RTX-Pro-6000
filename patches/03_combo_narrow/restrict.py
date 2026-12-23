"""Quarantine the 16-row shape and fall back on same-stream capture in a separate image."""
import sys,sysconfig,hashlib,py_compile
from pathlib import Path
assert __debug__
p=Path(sysconfig.get_paths()['purelib'])/'vllm/models/mistral/mistral_large5/nvidia/nemo_fullgraph.py'
digest=lambda:hashlib.sha256(p.read_bytes()).hexdigest()
before='c915d025691443943ac4dad12c8df55c43cdf3e99b8b299989f8b019b0eb25f0';after='91957687925042fc26267bedbdb7863625d6c0085dfacb01cd1cc18e20c62828'
if '--check' not in sys.argv:
    assert digest()==before and p.read_bytes().count(b'SIZES = (1, 2, 4, 8, 16)')==1
    body=p.read_bytes().replace(b'SIZES = (1, 2, 4, 8, 16)',b'SIZES = (1, 2, 4, 8)')
    p.write_bytes(body.replace(b'    if (not torch.is_inference_mode_enabled()',b'    if (torch.cuda.current_stream().cuda_stream == stream.cuda_stream\n            or not torch.is_inference_mode_enabled()'))
assert digest()==after
py_compile.compile(str(p),doraise=True);print('restricted',p.name,digest())
