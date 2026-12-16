"""Meaningful two-process Gloo checks for the Kaggle DDP entrypoint."""
import hashlib, json, os, pathlib, subprocess, sys, tempfile, time, unittest
ROOT=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'harness'))
from check_config import load_config


class KaggleDDPTests(unittest.TestCase):
    def test_pilot_config(self):
        c,errors=load_config(ROOT/'configs/config_v0.yaml',ROOT/'configs/kaggle_100m.yaml')
        self.assertEqual(errors,[]); self.assertEqual(c['distributed']['dp_size'],2)
        self.assertEqual(c['data_curriculum']['global_tokens_per_step'],512)
        self.assertEqual(c['model']['hidden_size'],384)

    def test_two_rank_repeat_resume_and_sharding(self):
        with tempfile.TemporaryDirectory(prefix='ddp_test_', dir=ROOT/'evidence') as temp:
            folder=pathlib.Path(temp)
            train_data=folder/'train.jsonl'; val_data=folder/'validation.jsonl'
            train_data.write_text('\n'.join(json.dumps({'text':text}) for text in ['A\n','The small model learns from a fixed sequence.\n'])+'\n',encoding='utf8')
            val_data.write_text('\n'.join(json.dumps({'text':text}) for text in ['Another held out example.\n','Validation stays independent.\n'])+'\n',encoding='utf8')
            def launch(name,stop=None,resume=None):
                run=folder/name; store=(folder/(name+'_store')).resolve().as_uri()
                handles=[]; procs=[]
                try:
                    for rank in range(2):
                        log=(folder/f'{name}_{rank}.log').open('w',encoding='utf8'); handles.append(log)
                        cmd=[sys.executable,str(ROOT/'harness/train_ddp.py'),'--override',str(ROOT/'configs/ddp_test.yaml'),
                             '--device','cpu','--backend','gloo','--world-size','2','--rank',str(rank),
                             '--init-method',store,'--out',str(run),'--seed','1234',
                             '--data-path',str(train_data),'--validation-data-path',str(val_data)]
                        if stop is not None: cmd+=['--stop-after',str(stop)]
                        if resume is not None: cmd+=['--resume',str(resume)]
                        env=os.environ.copy();env['PYTHONHASHSEED']='1234';env['OMP_NUM_THREADS']='1';env['G5_GLOO_LOOPBACK']='1'
                        procs.append(subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env))
                    deadline=time.monotonic()+55
                    while any(proc.poll() is None for proc in procs):
                        if any(proc.poll() not in (None,0) for proc in procs) or time.monotonic()>deadline:
                            for proc in procs:
                                if proc.poll() is None: proc.kill()
                            break
                        time.sleep(.1)
                    codes=[proc.wait() for proc in procs]
                finally:
                    for proc in procs:
                        if proc.poll() is None: proc.kill();proc.wait()
                    for log in handles: log.close()
                logs='\n'.join((folder/f'{name}_{rank}.log').read_text(encoding='utf8') for rank in range(2)); (ROOT/'evidence'/f'{name}_console.txt').write_text(logs,encoding='utf8')
                self.assertEqual(codes,[0,0],logs)
                return run
            a=launch('full_a'); b=launch('full_b'); paused=launch('paused',2)
            resumed=launch('resumed',resume=paused/'checkpoint.pt')
            for other in [b,resumed]:
                self.assertEqual((a/'loss.txt').read_bytes(),(other/'loss.txt').read_bytes())
                self.assertEqual((a/'total_loss.txt').read_bytes(),(other/'total_loss.txt').read_bytes())
                self.assertEqual(json.loads((a/'summary.json').read_text())['final_model_sha256'],
                                 json.loads((other/'summary.json').read_text())['final_model_sha256'])
            records=[json.loads(line) for line in (a/'metrics.jsonl').read_text().splitlines()]
            self.assertEqual(len(records),4)
            for record in records:
                self.assertEqual(record['curriculum/tokens_per_step'],20)
                ranks=record['ranks']; self.assertEqual([r['local_tokens'] for r in ranks],[10,10])
                self.assertFalse(set(ranks[0]['window_indices'])&set(ranks[1]['window_indices']))
                self.assertIn('val/bpb',record)
            self.assertTrue(any(r['ranks'][0]['microbatches']!=r['ranks'][1]['microbatches'] for r in records))
            summary=json.loads((a/'summary.json').read_text())
            self.assertTrue(summary['rank_models_identical']); self.assertEqual(summary['nan_count'],0)
            self.assertEqual((a/'alarms.jsonl').read_text(),'')
            # Lightweight numerical evidence; never retain bulky checkpoints.
            evidence=ROOT/'evidence/ddp_gloo';evidence.mkdir(parents=True,exist_ok=True)
            for run in [a,b,resumed]:
                (evidence/(run.name+'_loss.txt')).write_bytes((run/'loss.txt').read_bytes())
            result=dict(two_process_gloo=True,seed_repeat_empty_diff=True,resume_empty_diff=True,
                        distinct_rank_window_shards=True,unequal_microbatch_counts_tested=True,
                        global_token_budget=20,rank_models_identical=True,nan_count=0,
                        loss_sha256=hashlib.sha256((a/'loss.txt').read_bytes()).hexdigest(),
                        final_model_sha256=summary['final_model_sha256'],
                        scope='Small regression model on two CPU/Gloo ranks; Kaggle CUDA/NCCL pending')
            (evidence/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf8')

if __name__=='__main__': unittest.main()
