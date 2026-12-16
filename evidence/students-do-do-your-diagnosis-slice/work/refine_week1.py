import pathlib,re
r=pathlib.Path('outputs/team5-week1-audited/teams/05-architecture')
p=r/'configs/config_v0.yaml';s=p.read_text();s=re.sub(r'(  (?:num_experts|num_experts_per_tok|shared_experts):[^#]+)# source:.*',r'\1# source: Instructor G6 architecture clarification: 8 routed, top-2, 1 shared expert',s);s=s.replace('type: "gqa"  # source: G5 explicit experimental default, 26 Oct; hypothesis rather than TSAI-approved production choice','type: "gqa"  # source: Instructor G6 accepted architecture clarification');p.write_text(s)
p=r/'harness/train.py';s=p.read_text();s=s.replace("f.suffix in ('.py','.yaml','.md')", "f.suffix in ('.py','.yaml','.md','.json')")
s=s.replace("initial=evaluate(train);initial_val=evaluate(val);last_eval=initial;history=[];start_time=time.perf_counter()", "try:\n        initial=evaluate(train);initial_val=evaluate(val)\n    except FloatingPointError:\n        alarm('alarm/nonfinite_activation',0);metrics.close();trace.close();alarms.close();raise\n    last_eval=initial;history=[];start_time=time.perf_counter()")
s=s.replace("rows=[train[(step-1)*batch_size%len(train)+i] if (step-1)*batch_size%len(train)+i<len(train) else train[((step-1)*batch_size+i)%len(train)] for i in range(batch_size)]", "rows=[train[((step-1)*batch_size+i)%len(train)] for i in range(batch_size)]")
p.write_text(s)
p=r/'harness/verify_runs.py';s=p.read_text();s=s.replace("records and finite(records)","records and finite(records)\n  for rec in records:\n   assert math.isclose(rec['train/token_perplexity'],math.exp(rec['train/ce']),rel_tol=1e-12)\n   assert math.isclose(rec['train/bpb'],rec['train/ce']*rec['train/valid_tokens']/(math.log(2)*rec['train/raw_utf8_bytes']),rel_tol=1e-6)")
p.write_text(s)
