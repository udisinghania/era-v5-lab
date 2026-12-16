"""Native alarm positive controls; uses a disposable tiny CPU model."""
import copy, pathlib, sys


def native_guard_checks(root):
    import torch
    root=pathlib.Path(root);sys.path.insert(0,str(root/'harness'))
    from check_config import load_config
    from model import ActivationHookManager, Model
    c,errors=load_config(root/'configs/config_v0.yaml',root/'configs/tiny_moe.yaml')
    assert not errors,errors
    settings=copy.deepcopy(c['explainability'])
    settings['sae_probe'].update(enabled=True,feature_count=8,top_k=1,dead_feature_window=2,dead_feature_fraction_threshold=.5)
    with torch.random.fork_rng(devices=[]):
        hooks=ActivationHookManager(settings)
        for i in range(2):
            hooks.begin(True)
            hooks.capture('resid_mid',0,torch.zeros(1,2,4),torch.ones(1,2,dtype=torch.bool))
            if i==0:assert not hooks.events
        assert any(event['name']=='alarm/sae_dead_features' for event in hooks.events)
        assert hooks.metrics[('resid_mid',0)]['feature_l0']==0
        torch.manual_seed(1234)
        model=Model(c,root/'assets/tokenizer.json').eval()
        with torch.no_grad():next(model.embedding.parameters()).fill_(float('nan'))
        ids=torch.tensor([[c['tokenizer']['bos_id'],1,2]])
        try:
            with torch.no_grad():model(ids,torch.tensor([[1,2,3]]))
        except FloatingPointError as exc:
            assert 'alarm/nonfinite_activation' in str(exc)
        else:raise AssertionError('Injected NaN was not detected')
    return dict(status='PASS',synthetic_dead_feature_alarm_triggered=True,
                injected_nan_activation_detected=True,
                scope='Native alarm positive controls on disposable tiny CPU model; no distributed crash-recovery test')

if __name__=='__main__':
    import json
    print(json.dumps(native_guard_checks(sys.argv[1]),indent=2))
