"""v7.11 dense-active trajectories, on-policy labels and neural-only inference."""
from dataclasses import replace
import inspect
import torch
import pytest
from twm_v711.dense_world import dense_template,action_at,scheduled_world,teacher_trajectory
from twm_v711.model import DenseTrajectoryEnergy,load
from twm_v711.inference import diagnose,predict
from twm_v711.evaluate import evaluate_trajectory
from twm_v77.world import reference_transition,write_joint

@pytest.fixture(scope='module')
def fitted():
    return load('checkpoints_v711/checkpoint_811.pt')

@pytest.mark.parametrize('amount',[1,2,3])
def test_sustained_actual_changes(amount):
    for seed in (95101,95102):
        worlds,edits=teacher_trajectory(seed,90,amount=amount)
        assert len(worlds)==90 and edits==90
        assert any(worlds[i].state!=worlds[i-1].state for i in range(1,90))

@pytest.mark.parametrize('seed',[811,812,813])
def test_trained_weights_valid_and_frozen_parent(seed):
    m=load(f'checkpoints_v711/checkpoint_{seed}.pt')
    w=scheduled_world(dense_template(seed),dense_template(seed).state,0)
    scores,locations=m(w)
    assert len(scores)==2**len(locations)
    assert torch.isfinite(scores).all()
    assert all(not x.requires_grad for x in m.parent.parameters())
    assert any(x.requires_grad for x in m.readout.parameters())


def test_pure_inference_does_not_call_reference(monkeypatch,fitted):
    import twm_v77.world as reference
    def blocked(*args,**kwargs):raise AssertionError('Reference used during inference')
    monkeypatch.setattr(reference,'reference_joint',blocked)
    monkeypatch.setattr(reference,'reference_transition',blocked)
    w=scheduled_world(dense_template(91401),dense_template(91401).state,4)
    assert predict(fitted,w)==diagnose(fitted,w)[:2]
    import twm_v711.model as model
    import twm_v711.inference as inference
    for mod in (model,inference):
        src=inspect.getsource(mod)
        assert 'reference_joint(' not in src and 'reference_transition(' not in src
        assert 'numeric_legal(' not in src and 'clamp(' not in src


def test_scheduled_actions_do_not_use_reference_state():
    world=dense_template(95150)
    changed=replace(world.state,stocks=tuple(s+1 for s in world.state.stocks))
    for tick in range(25):
        a=scheduled_world(world,world.state,tick)
        b=scheduled_world(world,changed,tick)
        assert a.proposals==b.proposals==action_at(world,tick)
        assert a.state!=b.state


def test_neural_residual_gets_gradients(fitted):
    from twm_v711.train import record
    w=scheduled_world(dense_template(95160),dense_template(95160).state,3)
    base,r,rel,y=record(fitted,w)
    fitted.zero_grad()
    torch.nn.functional.cross_entropy(fitted.energies(base,r,rel)[None],torch.tensor([y])).backward()
    assert any(p.grad is not None and float(p.grad.abs().sum())>0 for p in fitted.readout.parameters())
    assert all(p.grad is None for p in fitted.parent.parameters())


def test_onpolicy_training_labels_use_predicted_states(monkeypatch,fitted):
    from twm_v711 import train
    seen=[]
    def capture(model,world):
        seen.append(world.state.stocks)
        return (torch.zeros(16),torch.zeros(16,6,7),torch.zeros(16,1,12),0)
    def fake_parent(parent,world):
        stocks=list(world.state.stocks)
        stocks[0]+=1
        return replace(world.state,stocks=tuple(stocks)),True,dict(invalid_numeric=False,opposed_relations=0)
    monkeypatch.setattr(train,'record',capture)
    monkeypatch.setattr(train,'parent_diagnose',fake_parent)
    _,stats=train.dense_records(fitted,99091,episodes=1,length=3,onpolicy=True)
    assert len(seen)==3 and seen[1][0]==seen[0][0]+1
    assert stats['onpolicy'] and stats['worlds']==3


def test_no_posthoc_invalid_resource_repair():
    w=scheduled_world(dense_template(95180),dense_template(95180).state,0)
    # Same typed serializer as all prior TWM releases; wrong selections remain wrong.
    s,yes,diag=write_joint(w,((0,0),(0,0),(0,0),(0,0),(0,0),(0,0),(0,0)))
    assert yes
    assert s.stocks!=w.state.stocks
    assert diag['edits']==7


def test_trajectory_reports_first_failure_and_change_steps(fitted):
    r=evaluate_trajectory(fitted,95200,length=45,amount=2)
    assert r['teacher_change_steps']==45
    assert r['executed']<=45
    assert 0<=r['exact_change_steps']<=r['teacher_change_steps']
    assert r['first_error'] is None or 1<=r['first_error']<=45


def test_counterfactual_and_permutation(fitted):
    from twm_v710.evaluate import permutation,priority_pairs
    assert permutation(fitted,96000,count=3)['equivariant']==3
    assert priority_pairs(fitted,96020,count=3)['discriminating']==3


def test_zero_residual_close_to_parent():
    m=DenseTrajectoryEnergy()
    template=dense_template(95213)
    w=scheduled_world(template,template.state,0)
    base,_,_,_=m.features(w)
    scores,_=m(w)
    assert torch.max(torch.abs(scores-base))<.10

@pytest.mark.parametrize('schedule',['phase','scrambled'])
def test_unseen_action_script_is_state_independent(schedule):
    world=dense_template(96042)
    other=replace(world.state,stocks=tuple(s+1 for s in world.state.stocks))
    a=scheduled_world(world,world.state,12,schedule)
    b=scheduled_world(world,other,12,schedule)
    assert a.proposals==b.proposals
    assert a.state!=b.state
