"""v6.7 architecture and no-oracle validation."""
import ast
from pathlib import Path
import numpy as np
import pytest
import torch
from twm_v63.evaluate import load as load_base,exact_world
from twm_v63.inference import predict as inherited_predict
from twm_v63.train import make_cases
from twm_v61.world import permute
from twm_v67.model import CoupledTransition
from twm_v67.inference import predict
from twm_v67.evaluate import load

PARENT='checkpoints_v65/joint_mixed_seed654.pt'
CKPTS=['checkpoints_v67/coupled_seed671.pt','checkpoints_v67/coupled_seed672.pt']

def test_zero_residual_starts_exactly_at_parent():
    torch.manual_seed(42)
    base=load_base(PARENT);m=CoupledTransition(base)
    for w,a,law,_,_ in make_cases(334001,12):
        assert exact_world(predict(m,w,a,law),inherited_predict(base,w,a,law))

@pytest.mark.parametrize('path',CKPTS)
def test_artifacts_reload_and_produce_full_world(path):
    assert Path(path).exists()
    model=load(path)
    w,a,law,_,_=make_cases(334002,1)[0]
    p,details=predict(model,w,a,law,return_details=True)
    assert len(p.stocks)==len(w.stocks)
    assert set(details)=={'accepted','neural_stock_edits','neural_relation_edits'}

@pytest.mark.parametrize('path',CKPTS)
def test_predict_is_not_allowed_to_invoke_oracle(path,monkeypatch):
    import twm_v63.teacher as oracle
    import twm_v61.teacher as numeric_oracle
    monkeypatch.setattr(oracle,'reference_next',lambda *a,**k:(_ for _ in ()).throw(AssertionError('oracle')))
    monkeypatch.setattr(numeric_oracle,'transition',lambda *a,**k:(_ for _ in ()).throw(AssertionError('oracle')))
    m=load(path)
    w,a,law,_,_=make_cases(334003,1)[0]
    assert predict(m,w,a,law).stocks

@pytest.mark.parametrize('path',CKPTS)
def test_object_permutation_equivariance(path):
    m=load(path)
    rng=np.random.default_rng(21)
    for w,a,law,_,_ in make_cases(334004,8):
        perm=rng.permutation(len(w.stocks)).tolist()
        wp,ap=permute(w,a,perm)
        p=predict(m,w,a,law)
        rp=predict(m,wp,ap,law)
        pp,_=permute(p,a,perm)
        assert exact_world(pp,rp)

def test_inference_imports_no_teacher_and_has_no_clamp():
    for name in ('twm_v67/inference.py','twm_v67/model.py'):
        tree=ast.parse(Path(name).read_text())
        imports=[]
        for x in ast.walk(tree):
            if isinstance(x,ast.ImportFrom) and x.module:imports.append(x.module)
            if isinstance(x,ast.Import):imports.extend(y.name for y in x.names)
        assert not any(x.endswith('teacher') for x in imports)
    src=Path('twm_v67/inference.py').read_text()
    assert 'np.clip(' not in src and '.clamp(' not in src

def test_full_audit_contains_real_baselines():
    import json
    d=json.loads(Path('results_v67/heldout_audit.json').read_text())
    assert len(d['models'])==4
    assert d['models']['v65_seed654']['datasets']['ordinary']['total']==160
    assert d['models']['coupled_seed671']['datasets']['ordinary']['total']==160
    assert d['identical_cases_all_models']
