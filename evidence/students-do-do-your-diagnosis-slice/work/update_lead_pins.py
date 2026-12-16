from pathlib import Path
import shutil, hashlib, json

root=Path('outputs/g5-week2-harness-on-lead')
team=root/'teams/05-architecture'
lead=Path('D:/github_repos/shivanshu/era-v5-lab/teams/05-architecture')
for rel in ['configs/arms','experiments/plan_v1.md']:
    src=lead/rel; dst=team/rel
    if src.is_dir(): shutil.copytree(src,dst,dirs_exist_ok=True)
    else: shutil.copy2(src,dst)
plan_hash=hashlib.sha256((team/'experiments/plan_v1.md').read_text(encoding='utf8').encode()).hexdigest()
p=team/'configs/week2/runtime.yaml'
s=p.read_text().replace('5730f972c614619206359937c9befbacb3cb4af6','d15edd8').replace('5730f97','d15edd8')
s=s.replace('c2cd60df0e7e8098be149ffdfee69ff63488f6fee9e593ce7158234e7dd39ab4',plan_hash)
s=s.replace('reversible: null','reversible: false').replace('mtp: null','mtp: false')
s=s.replace('reversible: false  # source:', 'reversible: false  # source: G5 lead Monday harness decision;')
s=s.replace('mtp: false  # source:', 'mtp: false  # source: G5 lead Monday harness decision;')
p.write_text(s,encoding='utf8')
p=team/'harness/week2/config.py';s=p.read_text()
s=s.replace('if not number(m.get("mtp_weight")) or m["mtp_weight"]<0:','if m.get("mtp") is True and (not number(m.get("mtp_weight")) or m["mtp_weight"]<0):')
s=s.replace('m.get("mtp_weight")!=0.0','m.get("mtp_weight") not in (None,0.0)')
p.write_text(s,encoding='utf8')
p=team/'configs/week2/open_choices.json';d=json.loads(p.read_text())
for k in ['model.reversible','model.mtp']: d.pop(k,None)
d['model.mtp_weight']['note']='Unset by lead; inactive while MTP is off. Required before enabling MTP.'
d['optim.lr']['note']='Baseline 0.001 is timing-only; EXP-1 owns its rates; EXP-2 waits for screening/winner.'
p.write_text(json.dumps(d,indent=2),encoding='utf8')
p=team/'tests/test_week2_model.py';s=p.read_text();at='    def test_open_choice_metadata_matches_current_schema(self):'
tests='''    def test_lead_pins_and_inactive_mtp_weight(self):
        c=load_runtime(TEAM/"configs/arms/t1.yaml")
        self.assertIs(c["model"]["reversible"],False)
        self.assertIs(c["model"]["mtp"],False)
        self.assertIsNone(c["model"]["mtp_weight"])
        self.assertEqual(c["model"]["moe"]["dispatch"],"loop")
        self.assertEqual(c["model"]["ce_impl"],"torch")
        self.assertEqual(c["optim"]["lr"],0.001)
        self.assertFalse(any("MTP" in e for e in validate(c)))
    def test_muon_rate_and_comparison_remain_pending(self):
        c=load_runtime(TEAM/"configs/arms/exp2_muon.yaml")
        self.assertIsNone(c["optim"]["muon_lr"])
        self.assertIsNone(c["optim"]["lr"])
        a=load_runtime(TEAM/"configs/arms/exp2_adamw.yaml")
        self.assertIs(a["intended"]["comparison_final"],False)
'''
s=s.replace(at,tests+at);p.write_text(s,encoding='utf8')
p=team/'docs/HARNESS_PENDING.md';s=p.read_text().replace('unresolved baseline MTP/reversibility/normalization/bias/RoPE settings','unresolved normalization/bias/RoPE settings')
s+='\nConfirmed: reversibility off, MTP off, MTP weight unset/inactive. Baseline LR 0.001 is timing-only. Muon selection uses lowest held-out BPB. Candidate reviewed against lead d15edd8; own main may still lack those pins.\n'
p.write_text(s,encoding='utf8')
p=team/'docs/AFTER_LEAD_MERGE.md';p.write_text('''# Integration status

PR #180 is merged. This candidate is reconciled against lead commit d15edd8 (arm pinning follow-up). Confirm that follow-up is merged or available in your integration branch before running this overlay. Do not copy lead-owned files from this candidate over main.

Apply only PR_FILES.txt additions. The plan SHA deliberately rejects an older/different plan; do not refresh it without reviewing the plan. Baseline timing LR is not a quality-run choice. RoPE theta, expert bias, precise KE tying, official holdout and G8 integration remain pending. Real tied training/repeatability evidence remains pending.
''',encoding='utf8')
p=Path('work/verify_on_lead_candidate.py');s=p.read_text().replace("'unit_tests':50","'unit_tests':52").replace('Actual merged-main reconciliation after PR #180','Integration of lead d15edd8 arm pins into target checkout');p.write_text(s)
print('Updated candidate for d15edd8; lead-owned files copied only into workspace test fixture.')
