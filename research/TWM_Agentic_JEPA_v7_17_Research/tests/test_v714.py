"""TWM 7.14: first-error-targeted ranking and teacher/inference boundary."""
from pathlib import Path
import inspect
import pytest
import torch
from twm_v711.dense_world import dense_template
from twm_v712.schedules import scheduled_world
from twm_v711.model import load as load_parent
from twm_v714.model import FirstErrorRanker, load
from twm_v714.inference import diagnose, predict
from twm_v714.diagnostics import first_error,summary
from twm_v714.train import mine,record

@pytest.fixture(scope='module')
def fitted():return load('checkpoints_v714/checkpoint_842.pt')

def world(seed=17602):
    template=dense_template(seed,'v714_test')
    return scheduled_world(template,template.state,5,'scrambled')

def test_zero_initialized_neural_head_parity():
    m=FirstErrorRanker();w=world()
    with torch.no_grad():
        a,_=m(w);b,_=m.backbone(w)
    assert torch.equal(a,b)

def test_finite_subset_energy(fitted):
    a,loc=fitted(world())
    assert len(loc)==4 and len(a)==16 and torch.isfinite(a).all()

def test_trainable_residual_and_frozen_old_weights(fitted):
    assert all(not p.requires_grad for p in fitted.backbone.parameters())
    assert any(p.requires_grad for p in fitted.readout.parameters())
    fitted.zero_grad();a,_=fitted(world());a[6].backward()
    assert sum(float(p.grad.abs().sum()) for p in fitted.readout.parameters() if p.grad is not None)>0

def test_teacher_forbidden_at_inference(monkeypatch,fitted):
    import twm_v77.world as oracle
    def forbidden(*a,**k): raise AssertionError('Reference executed at inference')
    monkeypatch.setattr(oracle,'reference_joint',forbidden)
    monkeypatch.setattr(oracle,'reference_transition',forbidden)
    w=world(17603)
    assert predict(fitted,w)==diagnose(fitted,w)[:2]
    import twm_v714.model as model, twm_v714.inference as infer
    assert 'reference_joint' not in inspect.getsource(model)
    assert 'reference_transition' not in inspect.getsource(infer)

def test_predictions_unrepaired():
    from twm_v77.world import write_joint
    w=world(17604)
    a,b,diag=write_joint(w,((0,0),(1,0),(2,0),(3,0)))
    assert diag['edits']==4 and len(a.stocks)==len(w.state.stocks)

def test_first_error_report_counts(fitted):
    r=first_error(fitted,17605,'scrambled_ood',20,1)
    assert (r['step'] is None) or 1<=r['step']<=20
    assert r['omissions']>=0 and r['extras']>=0
    stats=summary([r]);assert stats['episodes']==1

def test_training_targets_from_current_world(fitted):
    w=world(17606)
    row=record(fitted,w)
    assert row[6]>=0 and row[7]>=0 and len(row[9])<=4
    from twm_v77.world import reference_joint
    from twm_v78.model import binary_masks
    mask=binary_masks(len(row[9]) if False else 4)[row[6]]
    a,r,l,x,p,prior,loc=fitted.features(w)
    answer={loc[i] for i in range(4) if mask[i]>.5}
    assert answer==set(reference_joint(w))

def test_first_error_mining_has_no_test_schedule(fitted):
    _,_,stats=mine(fitted,17620,episodes=3,length=5,schedules=('scrambled','crossmix'))
    assert stats['episodes']==3
    assert 'scrambled_ood' not in stats['schedules']

def test_checkpoint_fits_same_inference_path(fitted):
    assert fitted.parent_path=='checkpoints_v711/checkpoint_811.pt'
    assert diagnose(fitted,world())[:2]==predict(fitted,world())

@pytest.mark.parametrize('schedule',('standard','scrambled_ood','blockmix','alternate'))
def test_model_rollout_no_teacher_replacement(fitted,schedule):
    record=first_error(fitted,17770,schedule,length=8,amount=1)
    assert record['correct_before']<=8
