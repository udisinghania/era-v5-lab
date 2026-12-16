"""Prepare a matched 5%-vs-0% re-warm pair; never launch training.

Input must be a freshly verified fixed-shared upcycle from prepare_four_stage.py.
Both jobs retain exactly the same initializer (model, optimizer, RNG and stream).
"""
import argparse,copy,json,os,shutil
from pathlib import Path
from week2.growth_arm_import import read_arm
from week2.growth_optimizer import tree_sha256
from write_puzzle_configs import compile_commands,sha

def descriptor(original,warmup):
    result=copy.deepcopy(original)
    result['lineage']['lr_warmup_frac']=warmup
    result['lineage']['lr_comparison']='post_upcycle_5pct_vs_0pct'
    result['lineage']['conversion_sha256']=tree_sha256({k:v for k,v in result['lineage'].items()if k!='conversion_sha256'})
    result['seal']=tree_sha256({k:v for k,v in result.items()if k!='seal'})
    return result

def main():
    p=argparse.ArgumentParser()
    for name in ['prepared','source-manifest','data-root','mixture-config','out']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    original=read_arm(a.prepared/'A.json')
    if original['lineage']['stage_kind']!='upcycle' or original['lineage']['family_distinct'] or original['lineage']['calibration_seal']is not None:
        raise ValueError('Use the fixed-shared dense-to-MoE initializer')
    initializer=(a.prepared/original['initializer']['path']).resolve()
    if sha(initializer)!=original['initializer']['sha256']:raise ValueError('Initializer hash differs')
    pair=[]
    for label,warm in [('rewarm_5pct',.05),('no_rewarm',0.)]:
        target=a.out/label/'prepared';target.mkdir(parents=True)
        dest=target/initializer.name
        try:os.link(initializer,dest)
        except OSError:shutil.copyfile(initializer,dest)
        d=descriptor(original,warm);d['initializer']['path']=dest.name
        d['seal']=tree_sha256({k:v for k,v in d.items()if k!='seal'})
        (target/'A.json').write_text(json.dumps(d,indent=2));read_arm(target/'A.json')
        compiled=compile_commands(target,a.source_manifest,a.data_root,a.out/label/'runs',mixture_config=a.mixture_config)
        pair.append(dict(label=label,warmup_frac=warm,initializer_sha256=d['initializer']['sha256'],budget=d['budget'],jobs=compiled['jobs']))
    if pair[0]['initializer_sha256']!=pair[1]['initializer_sha256'] or pair[0]['budget']!=pair[1]['budget']:raise ValueError('Unmatched LR pair')
    (a.out/'lr-pair.json').write_text(json.dumps(dict(status='PREPARED_NOT_RUN',scope='Early screen; below TSAI protocol',seed=original['seed'],pair=pair),indent=2))
    print('Matched LR pair prepared; no training launched:',a.out)

if __name__=='__main__':main()
