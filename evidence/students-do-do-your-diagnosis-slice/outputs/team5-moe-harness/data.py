"""Document-bounded windows: no cross-document prediction or attention."""
import gzip,json,pathlib
from functools import lru_cache
import numpy as np
from common import open_jsonl

class Windows:
    def __init__(self,folder,split,context):
        root=pathlib.Path(folder);self.context=context
        self.tokens=np.memmap(root/(split+'.tokens.uint32.bin'),dtype='<u4',mode='r');self.windows=[]
        with open_jsonl(root/(split+'.jsonl.gz')) as f:
            for line in f:
                row=json.loads(line);start=row['token_offset'];length=row['stored_tokens']
                for offset in range(0,length-1,context):self.windows.append((start+offset,min(context+1,length-offset)))
        if not self.windows:raise ValueError('No next-token windows')
    def close(self):
        self.tokens._mmap.close()
    def batch(self,indices):
        x=np.full((len(indices),self.context),130726,dtype=np.int64);y=np.full_like(x,-100)
        for b,i in enumerate(indices):
            start,length=self.windows[int(i)];values=self.tokens[start:start+length].astype(np.int64)
            x[b,:length-1]=values[:-1];y[b,:length-1]=values[1:]
        return x,y

@lru_cache(maxsize=2)
def epoch_order(size,seed,epoch):
    return np.random.default_rng(seed+epoch).permutation(size)

def batch_indices(step,micro,rank,world,global_batch,micro_batch,size,seed):
    # Shared deterministic epoch permutations; disjoint rank positions until epoch wrap.
    positions=step*global_batch+micro*world*micro_batch+rank*micro_batch+np.arange(micro_batch)
    result=[]
    for position in positions:
        epoch,offset=divmod(int(position),size)
        order=epoch_order(size,seed,epoch)
        result.append(int(order[offset]))
    return result
