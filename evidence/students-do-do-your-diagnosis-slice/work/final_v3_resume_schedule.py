import pathlib
p=pathlib.Path('outputs/team5-week1-audited-v3/teams/05-architecture/harness/train.py');s=p.read_text(encoding='utf8').replace("if step%c['training']['eval_every']==0 or step==stop:","if step%c['training']['eval_every']==0 or step==c['training']['steps']:")
s=s.replace("stop=min(args.stop_after or c['training']['steps'],c['training']['steps']);clock", "stop=min(args.stop_after if args.stop_after is not None else c['training']['steps'],c['training']['steps']);clock")
s=s.replace("if stop<start_step-1:raise ValueError('stop-after precedes resumed update')", "if stop<1 or stop<start_step-1:raise ValueError('stop-after must be positive and not precede resumed update')")
p.write_text(s,encoding='utf8')
