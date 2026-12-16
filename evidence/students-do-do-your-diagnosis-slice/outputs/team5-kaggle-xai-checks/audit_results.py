"""Audit saved Kaggle logs without training or changing checkpoint provenance."""
import argparse, hashlib, json, math, pathlib, zipfile


class Results:
    def __init__(self,path):
        self.path=pathlib.Path(path)
        self.archive=zipfile.ZipFile(self.path) if self.path.is_file() else None
    def read(self,name):
        return self.archive.read(name) if self.archive else (self.path/name).read_bytes()
    def exists(self,name):
        return name in self.archive.namelist() if self.archive else (self.path/name).exists()
    def close(self):
        if self.archive:self.archive.close()


def audit(results_path):
    data=Results(results_path)
    try:
        manifest=json.loads(data.read('runs/pilot_200/manifest.json'))
        summary=json.loads(data.read('runs/pilot_200/summary.json'))
        rows=[json.loads(line) for line in data.read('runs/pilot_200/metrics.jsonl').splitlines()]
        c=manifest['config']; checks=[]
        def check(ok,message):
            if not ok:raise AssertionError(message)
        def close(a,b):return math.isclose(a,b,rel_tol=2e-6,abs_tol=2e-6)
        def finite(value):
            if isinstance(value,dict):return all(finite(v) for v in value.values())
            if isinstance(value,list):return all(finite(v) for v in value)
            return math.isfinite(value) if isinstance(value,float) else True
        check(finite(rows),'Nonfinite JSON metric')
        check(len(rows)==summary['completed_steps'],'Missing metric records')
        check([r['step'] for r in rows]==list(range(1,len(rows)+1)),'Step order/duplicates')
        checks+=['All metric numbers finite','Complete ordered per-step records']
        telemetry=[]; cosines=[]; norms=[]; attention=[]; global_entropies=[]; router_z=[]
        for row in rows:
            n=row['train/valid_tokens']; nbytes=row['train/raw_utf8_bytes']; ce=row['loss/ce']
            check(n==c['data_curriculum']['global_tokens_per_step'],'Global valid-token budget')
            check(close(row['train/perplexity'],math.exp(ce)),'Training PPL formula')
            check(close(row['train/bpb'],ce*n/(math.log(2)*nbytes)),'Training BPB formula')
            check(close(row['train/ce_loss'],ce),'CE alias')
            total=ce+row['curriculum/moe_aux_loss_coeff']*row['loss/moe_aux']+c['moe']['router_z_coefficient']*row['loss/router_z']+c['output']['logit_z_coefficient']*row['loss/logit_z']+c['embeddings_ke2']['mtp_loss_weight']*row['loss/mtp']
            check(close(total,row['loss/total']),'Total loss coefficient accounting')
            ranks=row['ranks']; check(len(ranks)==manifest['world_size'],'Rank metric count')
            check(sum(r['local_tokens'] for r in ranks)==n,'Rank/global token sum')
            check(not set(ranks[0]['window_indices'])&set(ranks[1]['window_indices']),'Rank windows overlap')
            active=c['explainability']['enabled'] and (row['step']==1 or row['step']%c['explainability']['tap_every_steps']==0)
            if active:telemetry.append(row['step'])
            for layer in range(c['model']['num_layers']):
                global_counts=[0.]*c['moe']['num_experts']
                for rank in ranks:
                    stats=rank['layers'][layer]; counts=stats['moe/expert_counts']
                    check(close(sum(counts),rank['local_tokens']*c['moe']['num_experts_per_tok']),'Expert assignment counts')
                    if c['moe']['dropless_moe']:check(stats['moe/dropped_token_ratio']==0,'Unexpected dropped token')
                    fractions=[v/sum(counts) for v in counts]
                    entropy=-sum(p*math.log(p) for p in fractions if p)/math.log(len(counts))
                    check(close(stats['moe/utilization_entropy'],entropy),'Expert entropy formula')
                    router_z.append(stats['moe/router_z_loss'])
                    global_counts=[a+b for a,b in zip(global_counts,counts)]
                    if active:
                        cosine=stats['explain/residual_cosine']; norm=stats['explain/residual_l2']
                        check(-1.000001<=cosine<=1.000001 and norm>=0,'Residual telemetry bounds')
                        values=stats['explain/attention_entropy_per_head']
                        check(len(values)==c['attention']['query_heads'],'Attention entropy head count')
                        check(all(0<=v<=math.log(row['curriculum/seq_len'])+1e-5 for v in values),'Attention entropy bounds')
                        cosines.append(cosine);norms.append(norm);attention.extend(values)
                p=[v/sum(global_counts) for v in global_counts]
                global_entropies.append(-sum(v*math.log(v) for v in p if v)/math.log(len(p)))
            if 'val/perplexity' in row:
                check(close(row['val/perplexity'],math.exp(row['val/ce_loss'])),'Validation PPL formula')
                check(close(row['val/bpb'],row['val/ce_loss']*summary['final_validation']['tokens']/(math.log(2)*summary['final_validation']['bytes'])),'Validation BPB formula on fixed sample')
                check(close(row['val/bpb'],row['eval/bpb']),'Held-out metric alias')
        checks+=['Exact global token accounting','Training/validation PPL and BPB formulas','Loss component/weight accounting',
                 'Disjoint rank window indices','Per-layer expert assignment and entropy accounting',
                 'Residual cosine/norm and per-head attention entropy bounds']
        for file in ['loss.txt','total_loss.txt']:
            check(data.read('runs/smoke_a/'+file)==data.read('runs/smoke_b/'+file),'Seed repeat '+file)
        check(json.loads(data.read('runs/smoke_a/summary.json'))['final_model_sha256']==json.loads(data.read('runs/smoke_b/summary.json'))['final_model_sha256'],'Repeat weight hashes')
        check(data.read('runs/pilot_200/loss.txt').splitlines()[:5]==data.read('runs/smoke_a/loss.txt').splitlines(),'Resumed loss prefix')
        for folder in ['smoke_a','smoke_b','pilot_200']:check(not data.read('runs/'+folder+'/alarms.jsonl').strip(),'Recorded alarm')
        checks+=['Kaggle smoke repeat CE/total traces and weights identical','Resumed trace preserves initial five steps','No recorded alarms']
        return dict(status='PASS',checks=checks,steps=len(rows),xai_steps=telemetry,
            xai_residual_cosine_range=[min(cosines),max(cosines)],residual_l2_range=[min(norms),max(norms)],
            attention_entropy_nats_range=[min(attention),max(attention)],
            global_expert_entropy_normalized_range=[min(global_entropies),max(global_entropies)],
            router_z_loss_range=[min(router_z),max(router_z)],
            logit_lens_enabled=c['explainability']['enable_logit_lens'],sae_probe_enabled=c['explainability']['sae_probe']['enabled'],
            checkpoint_resume_execution='Confirmed steps 6..200 continued from smoke checkpoint',
            checkpoint_contents='Not included in results ZIP; inspect on Kaggle',
            checkpoint_bitwise_equivalence='Needs uninterrupted-vs-resumed comparison',
            xai_gradient_nonperturbation='Needs XAI-on/off loss comparison on Kaggle',
            alarm_fault_injection='No alarm is not a fault-injection test',
            scope='Telemetry/accounting validation; no trained-SAE interpretation or calibrated health thresholds claimed')
    finally:data.close()


def inspect_checkpoint(checkpoint_path,run_dir):
    import torch
    path=pathlib.Path(checkpoint_path);run=pathlib.Path(run_dir)
    state=torch.load(path,map_location='cpu',weights_only=True)
    summary=json.loads((run/'summary.json').read_text());manifest=json.loads((run/'manifest.json').read_text())
    required=['model','optimizers','scheduler','curriculum','active_stage','rank_states','records','initial_validation','identity','step','manifest']
    missing=[key for key in required if key not in state]
    if missing:raise AssertionError('Missing checkpoint fields: '+str(missing))
    assert state['step']==summary['completed_steps']
    assert len(state['records'])==state['step']
    assert state['scheduler']['step']==state['step']
    assert state['curriculum']['step']==state['step']
    assert state['curriculum']['tokens_seen']==summary['tokens_seen']
    assert state['identity']['config']==manifest['config']
    assert len(state['rank_states'])==manifest['world_size']
    assert len(state['optimizers'])==len(manifest['optimizer_groups']['optimizer_order'])
    digest=hashlib.sha256()
    for name,tensor in sorted(state['model'].items()):
        assert torch.isfinite(tensor).all(),name
        digest.update(name.encode());digest.update(tensor.contiguous().numpy().tobytes())
    assert digest.hexdigest()==summary['final_model_sha256'],'Checkpoint vs final model hash mismatch'
    for local in state['rank_states']:
        assert all(key in local for key in ['sampler','rng','probe_histories'])
        assert all(key in local['sampler'] for key in ['generator','orders','positions'])
        assert all(key in local['rng'] for key in ['python','numpy','cpu','cuda'])
        assert local['rng']['cuda'] is not None
        assert len(local['sampler']['orders'])==len(local['sampler']['positions'])
        for order,position in zip(local['sampler']['orders'],local['sampler']['positions']):assert 0<=position<=len(order)
    return dict(status='PASS',step=state['step'],file_bytes=path.stat().st_size,
                optimizers=manifest['optimizer_groups']['optimizer_order'],rank_state_count=len(state['rank_states']),
                checkpoint_matches_final_model_hash=True,scheduler_and_token_counters_match=True,
                sampler_and_rng_fields_present=True,
                retention_files=[p.name for p in sorted(run.glob('checkpoint_step_*.pt'))],
                note='Contents and final weights verified. Exact resumed trajectory still requires uninterrupted comparison.')


def main():
    p=argparse.ArgumentParser();p.add_argument('--results',required=True);p.add_argument('--out');a=p.parse_args()
    report=audit(a.results);text=json.dumps(report,indent=2);print(text)
    if a.out:pathlib.Path(a.out).write_text(text,encoding='utf8')

if __name__=='__main__':main()
