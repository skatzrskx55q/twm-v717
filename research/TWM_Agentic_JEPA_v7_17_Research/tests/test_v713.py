"""Tests of law graph energy and boundary of neural vs reference simulation."""
from dataclasses import replace
from pathlib import Path
import inspect
import pytest
import torch
from twm_v711.dense_world import dense_template
from twm_v712.schedules import scheduled_world,TRAIN_SCHEDULES,TEST_ONLY_SCHEDULES
from twm_v78.model import binary_masks
from twm_v77.world import write_joint
from twm_v713.model import LawInteractionEnergy,load
from twm_v713.inference import predict,diagnose

@pytest.fixture(scope='module')
def fitted():return load('checkpoints_v713/checkpoint_831.pt')

def sample(seed=145032,schedule='scrambled',tick=4):
    base=dense_template(seed,domain='v713_test');return scheduled_world(base,base.state,tick,schedule)

def test_proposal_graph_shapes(fitted):
    base,res,rel,x,p,pri,loc=fitted.features(sample())
    assert x.shape==(4,14) and p.shape==(4,4,5)
    assert len(pri)==len(loc)==4 and len(base)==len(res)==len(rel)==16
    assert len(fitted.energies(base,res,rel,x,p,pri))==16

def test_finite_all_subsets(fitted):
    scores,_=fitted(sample(schedule='crossmix',tick=8))
    assert torch.isfinite(scores).all()
    assert scores.ndim==1

def test_backbone_frozen(fitted):
    assert all(not p.requires_grad for p in fitted.backbone.parameters())
    assert any(p.requires_grad for p in fitted.node.parameters())

def test_score_gradient_reaches_law_graph(fitted):
    w=sample(145040,'scrambled',9)
    row=fitted.features(w)
    fitted.zero_grad()
    scores=fitted.energies(*row[:6]);scores[3].backward()
    assert sum(float(p.grad.abs().sum()) for p in fitted.edge.parameters() if p.grad is not None)>0

def test_model_selection_no_oracle(monkeypatch,fitted):
    import twm_v77.world as world
    def boom(*args,**kwargs):raise AssertionError('reference inside inference')
    monkeypatch.setattr(world,'reference_joint',boom)
    monkeypatch.setattr(world,'reference_transition',boom)
    assert predict(fitted,sample())==diagnose(fitted,sample())[:2]
    import twm_v713.model as model, twm_v713.inference as inference
    for src in (inspect.getsource(model),inspect.getsource(inference)):
        assert 'from twm_v77.world import reference_' not in src

def test_neural_inference_never_repairs():
    w=sample(145060)
    # Force one over-large-effect proposal via the typed infrastructure;
    # the serializer does not silently reject the write.
    selected=((0,0),(1,0),(2,0),(3,0))
    state,changed,diag=write_joint(w,selected)
    assert changed and diag['edits']==4
    assert len(state.stocks)==len(w.state.stocks)

def test_parent_scores_still_present(fitted):
    a,r,l,x,p,pri,loc=fitted.features(sample())
    with torch.no_grad():
        base=fitted.backbone.energies(a,r,l)
        scores=fitted.energies(a,r,l,x,p,pri)
    assert base.shape==scores.shape and torch.isfinite(base).all()

def test_load_ablation_checkpoint():
    m=load('checkpoints_v713/checkpoint_833.pt')
    assert not m.graph
    scores,_=m(sample(145080))
    assert torch.isfinite(scores).all()

def test_train_schedules_do_not_include_test():
    assert set(TRAIN_SCHEDULES).isdisjoint(TEST_ONLY_SCHEDULES)

def test_heldout_actions_do_not_depend_on_world_state():
    w=dense_template(145090)
    other=replace(w.state,stocks=tuple(s+1 for s in w.state.stocks))
    for schedule in TEST_ONLY_SCHEDULES:
        assert scheduled_world(w,w.state,5,schedule).proposals==scheduled_world(w,other,5,schedule).proposals

@pytest.mark.parametrize('schedule',('standard','scrambled_ood','blockmix','alternate'))
def test_trajectory_is_real_autonomous(schedule,fitted):
    from twm_v712.evaluate import trajectory
    row=trajectory(fitted,145200,8,1,schedule)
    assert row['executed']<=8
    assert row['reference_changes']<=8
    assert row['completed']==(row['first_error'] is None and row['executed']==8)

def test_energy_uses_selected_vs_omitted(fitted):
    a,r,l,x,p,prior,loc=fitted.features(sample())
    scores=fitted.energies(a,r,l,x,p,prior)
    assert len(scores)==2**len(loc)
    assert len(binary_masks(len(loc)))==len(scores)

def test_training_label_uses_model_world():
    import twm_v713.train as tr
    m=load('checkpoints_v713/checkpoint_831.pt')
    rows,info=tr.collect(m,151232,episodes=1,length=2,onpolicy=True,schedules=('standard',))
    assert rows and info['onpolicy'] is True
    assert len(rows)==info['rows']
