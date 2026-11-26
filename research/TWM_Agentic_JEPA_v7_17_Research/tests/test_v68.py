"""v6.8 local relation edits: identity, security, equivariance, honesty of audit."""
import ast,json
from pathlib import Path
import numpy as np
import pytest
from twm_v63.evaluate import load as load_base,exact_world
from twm_v63.train import make_cases
from twm_v63.inference import predict as predict_base
from twm_v61.world import permute
from twm_v68.model import LocalFactTransition
from twm_v68.inference import predict
from twm_v68.evaluate import load

CKPTS=('checkpoints_v68/local_seed681.pt','checkpoints_v68/local_seed682.pt',
       'checkpoints_v68/hard_seed683.pt')

def test_zero_residual_preserves_full_world():
    b=load_base('checkpoints_v65/joint_mixed_seed654.pt')
    m=LocalFactTransition(b)
    for w,a,l,_,_ in make_cases(6800101,8):
        assert exact_world(predict(m,w,a,l),predict_base(b,w,a,l))

@pytest.mark.parametrize('path',CKPTS)
def test_checkpoint_roundtrip(path):
    assert Path(path).is_file()
    m=load(path)
    w,a,l,_,_=make_cases(6800102,1)[0]
    prediction=predict(m,w,a,l)
    assert len(prediction.stocks)==len(w.stocks)
    assert hasattr(prediction,'nearby')

@pytest.mark.parametrize('path',CKPTS)
def test_object_order_equivariance(path):
    m=load(path);rng=np.random.default_rng(68)
    for w,a,l,_,_ in make_cases(6800103,6):
        perm=rng.permutation(len(w.stocks)).tolist()
        wp,ap=permute(w,a,perm)
        p=predict(m,w,a,l); pp=predict(m,wp,ap,l)
        remapped,_=permute(p,a,perm)
        assert exact_world(remapped,pp)

@pytest.mark.parametrize('path',CKPTS)
def test_oracle_not_used_in_inference(path,monkeypatch):
    import twm_v63.teacher as oracle
    import twm_v61.teacher as numeric
    monkeypatch.setattr(oracle,'reference_next',lambda *args,**kw: (_ for _ in ()).throw(AssertionError('gold oracle invoked')))
    monkeypatch.setattr(numeric,'transition',lambda *args,**kw: (_ for _ in ()).throw(AssertionError('gold oracle invoked')))
    m=load(path);w,a,l,_,_=make_cases(6800104,1)[0]
    assert len(predict(m,w,a,l).stocks)>0

def test_model_and_inference_do_not_import_oracle_or_clamp():
    for filename in ('twm_v68/model.py','twm_v68/inference.py'):
        src=Path(filename).read_text();tree=ast.parse(src)
        imports=[]
        for stmt in ast.walk(tree):
            if isinstance(stmt,ast.ImportFrom) and stmt.module:imports.append(stmt.module)
            elif isinstance(stmt,ast.Import):imports.extend(x.name for x in stmt.names)
        assert not any('teacher' in x for x in imports)
        assert '.clamp(' not in src and 'np.clip(' not in src

def test_audit_reports_changed_decisions_not_just_accuracy():
    j=json.loads(Path('results_v68/paired_diagnostic.json').read_text())
    assert all(j[str(seed)]['same_330_single_step_cases']==330 for seed in (681,682))
    assert 'changed_predictions' in j['681'] and 'regressions' in j['682']

def test_hard_mining_is_logged_as_negative_result():
    j=json.loads(Path('results_v68/hard_heldout.json').read_text())
    assert j['cases']==330 and j['hard_exact']==j['base_exact']
    assert j['corrected']==0
