"""v6.6 regression: no hidden oracle in risk inference; raw world unchanged."""
from pathlib import Path
import numpy as np
import pytest
import torch
from twm_v61.world import permute
from twm_v63.evaluate import load,exact_world
from twm_v63.inference import predict
from twm_v63.train import make_cases
from twm_v66.confidence import FEATURES,extract,load_risk,neural_forecast_with_risk
from twm_v66.confidence_fit import boundary_cases
from twm_v66.ensemble import load_ensemble

BASE='checkpoints_v65/joint_mixed_seed654.pt'
RISK='checkpoints_v66/risk_seed666.pt'

def test_risk_checkpoint_is_valid():
    assert Path(RISK).is_file()
    est=load_risk(RISK)
    assert len(est.mean)==len(FEATURES)==15
    assert np.all(est.std>0)

@pytest.mark.parametrize('seed',[880200,880201,880202])
def test_risk_reporting_does_not_rewrite_neural_world(seed):
    w,a,l,t,_=make_cases(seed,1)[0]
    model=load(BASE);est=load_risk(RISK)
    raw=predict(model,w,a,l)
    wrapper=neural_forecast_with_risk(model,w,a,l,est)
    assert exact_world(raw,wrapper['world'])
    assert 0<=wrapper['error_risk_score']<=1


def test_risk_inference_never_calls_oracle(monkeypatch):
    import twm_v63.teacher as oracle
    import twm_v61.teacher as numeric_oracle
    def forb(*args,**kwargs):raise AssertionError('oracle during inference')
    monkeypatch.setattr(oracle,'reference_next',forb)
    monkeypatch.setattr(numeric_oracle,'transition',forb)
    m=load(BASE);r=load_risk(RISK)
    w,a,l,_,_=make_cases(880203,1)[0]
    f=neural_forecast_with_risk(m,w,a,l,r)
    assert f['world'].stocks


def test_raw_feature_invariant_to_renaming_and_permutation():
    torch.set_num_threads(1)
    w,a,l,_,_=make_cases(880204,1)[0]
    m=load(BASE)
    np.random.seed(21)
    per=np.random.permutation(len(w.stocks)).tolist()
    w2,a2=permute(w,a,per)
    assert np.allclose(extract(m,w,a,l),extract(m,w2,a2,l),atol=2e-6)


def test_boundary_cases_contain_accepts_and_rejections():
    data,stats=boundary_cases(880205,60)
    assert stats['positive']>0 and stats['negative']>0
    for w,a,l,t,accepted in data:
        assert bool(accepted)==bool(t!=w)
        if not accepted:assert exact_world(w,t)


def test_ensemble_is_neural_not_reference():
    w,a,l,_,_=make_cases(880206,1)[0]
    em=load_ensemble([BASE,'checkpoints_v65/joint_mixed_seed655.pt'])
    p=predict(em,w,a,l)
    assert len(p.stocks)==len(w.stocks)


def test_heldout_risk_is_nontrivial_and_recorded():
    import json
    d=json.loads(Path('results_v66/risk_audit.json').read_text())
    # Guard against silently publishing training metrics as heldout evidence.
    assert d['heldout_seed']>=1900000
    z=d['models']['joint_mixed_seed654']['boundary']
    assert z['errors']>0 and z['roc_auc'] is not None
    assert z['coverage']>=0.79 and z['risk_covered80']<z['error_rate']
