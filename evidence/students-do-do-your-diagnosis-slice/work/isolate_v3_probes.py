import pathlib
p=pathlib.Path('outputs/team5-week1-audited-v3/teams/05-architecture/harness/model.py');s=p.read_text(encoding='utf8').replace('import array, math, pathlib, sys','import array, math, pathlib, sys, contextlib, random')
s=s.replace('        for callback in self.callbacks:callback(point,layer,detached.clone())', "        for callback in self.callbacks:\n            with isolated_probe_rng(detached.device):callback(point,layer,detached.clone())")
s=s.replace('            stats,active=self.probes[key](detached);history=', '            with isolated_probe_rng(detached.device):stats,active=self.probes[key](detached)\n            history=')
s+='''\n@contextlib.contextmanager
def isolated_probe_rng(device):
    import numpy as np
    python_state=random.getstate();numpy_state=np.random.get_state();devices=[device.index if device.index is not None else torch.cuda.current_device()] if device.type=='cuda' else []
    try:
        with torch.random.fork_rng(devices=devices):yield
    finally:random.setstate(python_state);np.random.set_state(numpy_state)
'''
p.write_text(s,encoding='utf8')
p=pathlib.Path('outputs/team5-week1-audited-v3/teams/05-architecture/tests/test_frontier.py');s=p.read_text(encoding='utf8').replace('from model import MoE,','from model import ActivationHookManager,MoE,')
s=s.replace(' def test_wsd_coupled_to_anneal(self):', ''' def test_callback_rng_isolation(self):
  import random,numpy as np
  manager=ActivationHookManager(C['explainability']);manager.begin(True)
  def callback(*args):torch.rand(7);random.random();np.random.random()
  manager.register(callback);x=torch.ones(1,3,96);torch_state=torch.get_rng_state().clone();python_state=random.getstate();numpy_state=np.random.get_state()
  manager.capture('resid_mid',0,x,torch.ones(1,3,dtype=torch.bool));self.assertTrue(torch.equal(torch_state,torch.get_rng_state()));self.assertEqual(python_state,random.getstate());self.assertTrue(np.array_equal(numpy_state[1],np.random.get_state()[1]))
 def test_wsd_coupled_to_anneal(self):''');p.write_text(s,encoding='utf8')
