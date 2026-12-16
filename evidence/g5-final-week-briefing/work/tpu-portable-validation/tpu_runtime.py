"""Explicit TPU runtime boundary; CPU is only a test backend."""
import importlib.metadata
import os
import random
from pathlib import Path

import numpy as np
import torch


class Runtime:
    def __init__(self,kind,cache=None):
        self.kind=kind;self.rank=0;self.world=1
        if kind=='xla':
            import torch_xla.core.xla_model as xm
            import torch_xla.runtime as xr
            self.xm=xm;self.xr=xr;self.rank=xr.global_ordinal();self.world=xr.world_size()
            if cache:xr.initialize_cache(str(Path(cache)/str(self.rank)),readonly=False)
            self.device=xm.xla_device()
        elif kind=='native':
            import torch_tpu  # noqa: F401: registers the tpu backend
            self.rank=int(os.environ.get('RANK','0'));self.world=int(os.environ.get('WORLD_SIZE','1'))
            self.device=torch.device('tpu')
            if self.world>1:
                import torch.distributed as dist
                dist.init_process_group('tpu_dist');self.dist=dist
        elif kind=='cpu-test':self.device=torch.device('cpu')
        else:raise ValueError('Unknown TPU backend')

    def sync(self):
        if self.kind=='xla':self.xm.mark_step(wait=True)
        elif self.kind=='native':torch.tpu.synchronize()

    def sum(self,values):
        if self.world==1:return values
        if self.kind=='xla':self.xm.all_reduce(self.xm.REDUCE_SUM,values,scale=1.0)
        else:
            for value in values:self.dist.all_reduce(value,op=self.dist.ReduceOp.SUM)
        return values

    def barrier(self,tag):
        if self.world==1:return
        if self.kind=='xla':self.xm.rendezvous(tag)
        else:self.dist.barrier()

    def amp(self):
        return torch.autocast(self.device.type,dtype=torch.bfloat16,enabled=self.kind!='cpu-test')

    def rng(self):
        backend=(self.xm.get_rng_state(str(self.device)) if self.kind=='xla' else
                 torch.tpu.get_rng_state() if self.kind=='native' else None)
        return dict(cpu=torch.get_rng_state(),python=random.getstate(),numpy=np.random.get_state(),backend=backend)

    def restore_rng(self,state):
        torch.set_rng_state(state['cpu']);random.setstate(state['python']);np.random.set_state(state['numpy'])
        if self.kind=='xla':self.xm.set_rng_state(state['backend'],str(self.device))
        elif self.kind=='native':torch.tpu.set_rng_state(state['backend'])

    def seed_device(self,seed):
        if self.kind=='xla':self.xm.set_rng_state(seed,str(self.device))
        elif self.kind=='native':torch.tpu.manual_seed(seed)

    def memory(self):
        if self.kind=='xla':return self.xm.get_memory_info(self.device)
        if self.kind=='native':
            return {name:getattr(torch.tpu,name)() for name in ['memory_allocated','max_memory_allocated']
                    if hasattr(torch.tpu,name)}
        return dict(scope='CPU test; no TPU memory measurement')


def versions(kind):
    result=dict(torch=str(torch.__version__),backend=kind)
    name={'xla':'torch-xla','native':'torch-tpu'}.get(kind)
    if name:result['runtime']=importlib.metadata.version(name)
    return result


def launch(worker,args,chips,kind):
    if kind=='xla':
        os.environ.setdefault('PJRT_DEVICE','TPU')
        import torch_xla
        torch_xla.launch(worker,args=(args,),nprocs=None if chips==8 else 1)
    else:
        # Native multi-chip launch is prepared by the parent CLI using the
        # public torch.tpu launch-environment helper and torchrun.
        worker(0,args)
