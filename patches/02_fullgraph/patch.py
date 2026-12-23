"""Install into a derived image; refuse changes to other versions."""
from pathlib import Path
import hashlib, sysconfig, shutil, py_compile
base = Path(sysconfig.get_paths()['purelib']) / 'vllm/models/mistral/mistral_large5/nvidia'
p = base / 'moe.py'
assert hashlib.sha256(p.read_bytes()).hexdigest() == 'a218ff458eec924da59b3adefc61750d26cf86550444746f82d86ba0963aa3ba'
s = p.read_text()
init = '        self.shared_experts = ClampedReLU2FeedForward('
assert s.count(init) == 1
s = s.replace(init, '''        from . import nemo_fullgraph
        self._nemo_side = nemo_fullgraph.setup(vllm_config, config)
''' + init)
start = s.index('        if gather_routed is not None:',s.index('class MistralLatentMoE'))
end = s.index('        shared_output = self.shared_experts(ffn_input)',start)
routed = s[start:end]
assert routed.count('self.experts(')==1 and routed.count('self.routed_expert_up_proj(')==1
# One copy of the original routed computation, unchanged for both paths.
s = s[:start] + '''        if (self._nemo_side is not None and not torch.compiler.is_compiling()
                and scatter is None and gather_routed is None):
            from . import nemo_fullgraph
            if nemo_fullgraph.eligible(self._nemo_side, ffn_input, router_input, down_proj_input):
                main = torch.cuda.current_stream(ffn_input.device)
                self._nemo_side.wait_stream(main)
                try:
                    with torch.cuda.stream(self._nemo_side):
                        shared_output = self.shared_experts(ffn_input)
                    routed_output = self._nemo_routed(router_input, down_proj_input, None, None)
                finally:
                    main.wait_stream(self._nemo_side)
                return routed_output, shared_output
        routed_output = self._nemo_routed(router_input, down_proj_input, scatter, gather_routed)
        shared_output = self.shared_experts(ffn_input)
        return routed_output, shared_output

    def _nemo_routed(self, router_input, down_proj_input, scatter, gather_routed):
''' + routed + '        return routed_output\n' + s[s.index('        return routed_output, shared_output',end)+len('        return routed_output, shared_output'):]
compile(s,str(p),'exec')
shutil.copyfile('nemo_fullgraph.py',base/'nemo_fullgraph.py')
p.write_text(s)
for path in (p,base/'nemo_fullgraph.py'):
    py_compile.compile(str(path),doraise=True)
    print(path.name,hashlib.sha256(path.read_bytes()).hexdigest())
