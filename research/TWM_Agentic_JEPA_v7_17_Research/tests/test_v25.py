"""v2.5 regression, ambiguity, extrapolation and no-label-in-inference tests."""
import random,subprocess,sys
import torch
import pytest
from twm.schema import Atom,Action,World
from twm_v25.data import multi_hop_episode
from twm_v25.model import AdaptiveTWMV25,adaptive_loss
from twm_v25.train import load
from twm_v25.stress import twin_endpoint_episode,pointer_tie

@pytest.fixture(scope='module')
def v25():return load()

@pytest.mark.parametrize('depth',[1,2,3,4,5,6,7,8,9,10])
def test_extrapolation_complete_state(v25,depth):
    for seed in (250,251,252):
        task=multi_hop_episode(random.Random(4000*depth+seed),
                 split='heldout_v25',hops=depth,distractors=4)
        predicted,valid,p,diag=v25.predict_audited(task.demonstration,task.target,task.action)
        assert valid and diag['status']=='complete'
        assert predicted.facts==task.truth.facts
        assert 1<=diag['reasoning_steps']<=10

@pytest.mark.parametrize('depth',[2,6,8])
def test_invalid_action_unmodified(v25,depth):
    task=multi_hop_episode(random.Random(15000+depth),split='heldout_v25',
                     hops=depth,distractors=4,valid=False)
    predicted,valid,p,diag=v25.predict_audited(task.demonstration,task.target,task.action)
    assert not valid and diag['status']=='invalid_action'
    assert predicted.facts==task.target.facts

@pytest.mark.parametrize('depth',[2,5,8])
def test_symmetry_correctly_abstains(v25,depth):
    task,chosen,twin=twin_endpoint_episode(random.Random(3000+depth),
                                       hops=depth,marker=False)
    state,valid,p,diag=v25.predict_audited(task.demonstration,task.target,task.action)
    assert valid
    assert diag['status']=='partial_ambiguous'
    assert diag['abstained_edits']
    margin,sel,gate=pointer_tie(v25,task)
    assert margin<1e-5
    assert not any('remote_effect' in a.pred for a in state.facts)

@pytest.mark.parametrize('depth',[2,5,8])
def test_extra_link_resolves_twin(v25,depth):
    task,chosen,twin=twin_endpoint_episode(random.Random(4000+depth),
                                          hops=depth,marker=True)
    state,valid,p,diag=v25.predict_audited(task.demonstration,task.target,task.action)
    assert valid and diag['status']=='complete'
    assert state.facts==task.truth.facts
    margin,sel,gate=pointer_tie(v25,task)
    assert sel==chosen and margin>.1


def test_target_rename_equivariance_long_route(v25):
    task=multi_hop_episode(random.Random(8933),split='heldout_v25',hops=8,distractors=4)
    state,ok,_=v25.predict(task.demonstration,task.target,task.action)
    names=tuple(sorted(task.target.entities))
    rename={x:f'opaque_{len(names)-i:03d}' for i,x in enumerate(names)}
    rep=lambda a:Atom(a.pred,tuple(rename.get(x,x) for x in a.args))
    reordered=World({rename[x]:k for x,k in reversed(list(task.target.entities.items()))},
                  frozenset(rep(f) for f in task.target.facts),task.target.rules)
    action=Action(task.action.name,tuple(rename[x] for x in task.action.args))
    new_state,ok2,_=v25.predict(task.demonstration,reordered,action)
    assert ok and ok2
    assert new_state.facts==frozenset(rep(a) for a in state.facts)


def test_recurrent_gate_is_trainable():
    task=multi_hop_episode(random.Random(9010),hops=4)
    m=AdaptiveTWMV25(graph_checkpoint='checkpoints/twm_v23_graph_pointer.pt')
    m.train();loss=adaptive_loss(m,task,depth=4)
    loss.backward()
    assert m.aligner.step_gate.grad is not None
    assert bool(m.aligner.step_gate.grad.abs()>0)
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in m.aligner.halt_head.parameters())


def test_inference_imports_no_oracle():
    code="import sys;import twm_v25.model;assert 'twm.oracle' not in sys.modules"
    subprocess.run([sys.executable,'-c',code],capture_output=True,text=True,check=True)


def test_no_target_candidate_enumeration(v25,monkeypatch):
    import twm_v2.model as v2
    import twm.schema as schema
    def fail(*args,**kw):raise AssertionError('No target effect list')
    monkeypatch.setattr(v2,'candidate_atoms',fail)
    monkeypatch.setattr(schema,'candidate_atoms',fail)
    t=multi_hop_episode(random.Random(10088),hops=7)
    out,ok,p,diag=v25.predict_audited(t.demonstration,t.target,t.action)
    assert ok and diag['status']=='complete' and out.facts==t.truth.facts


def test_no_target_mutation(v25):
    t=multi_hop_episode(random.Random(9900),hops=8)
    orig_entities=dict(t.target.entities);orig_facts=t.target.facts
    v25.predict_audited(t.demonstration,t.target,t.action)
    assert t.target.facts==orig_facts and t.target.entities==orig_entities


def test_shared_parameters_not_depth_specific(v25):
    assert v25.aligner.step_gate.numel()==1
    assert v25.aligner.memory_gate.numel()==1
    assert v25.aligner.max_steps==10

@pytest.mark.parametrize('hops',[1,4,8])
def test_oracle_free_symbolic_control_is_strong(v25,hops):
    from twm_v25.baselines import symbolically_transfer_with_neural_legality
    for seed in (101,102):
        task,chosen,twin=twin_endpoint_episode(random.Random(9000+hops*100+seed),
                           split='heldout_ctrl',hops=hops,marker=True)
        pred,meta=symbolically_transfer_with_neural_legality(
                           task.demonstration,task.target,task.action,v25)
        assert pred.facts==task.truth.facts
