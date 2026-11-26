"""v2.4 regression, invariance, and no-semantic-leakage tests."""
import random,subprocess,sys
from pathlib import Path
import pytest
import torch
from twm.schema import Atom,Action,World
from twm_v23.types import Demonstration
from twm_v24.data import multi_hop_episode
from twm_v24.model import RecurrentCrossGraphAligner,MultiHopTWM_V24
from twm_v24.train import load
from twm_v24.baselines import oracle_gated_symbolic_join


@pytest.fixture(scope='module')
def v24():
    return load()


@pytest.mark.parametrize('hops',[1,2,3,4])
def test_full_state_multiple_hops(v24,hops):
    for seed in [240,241,242,243,244]:
        task=multi_hop_episode(random.Random(seed),split='heldout',hops=hops,distractors=4)
        prediction,valid,_=v24.predict(task.demonstration,task.target,task.action)
        assert valid and prediction.facts==task.truth.facts


def test_invalid_action_noop(v24):
    task=multi_hop_episode(random.Random(505),split='heldout',hops=4,valid=False)
    prediction,valid,_=v24.predict(task.demonstration,task.target,task.action)
    assert not valid and prediction.facts==task.target.facts


def test_actual_no_effect_candidates(v24):
    from twm.schema import candidate_atoms
    t=multi_hop_episode(random.Random(606),hops=4)
    assert all(not r.additions and not r.removals for r in t.target.rules.values())
    assert any(a not in candidate_atoms(t.target,t.action)
               for a in t.truth.facts-t.target.facts)
    out,ok,_=v24.predict(t.demonstration,t.target,t.action)
    assert ok and out.facts==t.truth.facts


def test_changed_id_equivariance(v24):
    t=multi_hop_episode(random.Random(721),split='heldout',hops=4,distractors=3)
    before,_,_=v24.predict(t.demonstration,t.target,t.action)
    rename={s:f'new_id_{idx*43+3}' for idx,s in enumerate(reversed(sorted(t.target.entities)))}
    repl=lambda fact:Atom(fact.pred,tuple(rename.get(a,a) for a in fact.args))
    reordered=World({rename[s]:kind for s,kind in reversed(list(t.target.entities.items()))},
                    frozenset(repl(f) for f in t.target.facts),t.target.rules)
    action=Action(t.action.name,tuple(rename[a] for a in t.action.args))
    after,ok,_=v24.predict(t.demonstration,reordered,action)
    assert ok and after.facts==frozenset(repl(f) for f in before.facts)


def test_target_world_not_mutated(v24):
    t=multi_hop_episode(random.Random(842),hops=2)
    old_entities=dict(t.target.entities);old_facts=t.target.facts
    v24.predict(t.demonstration,t.target,t.action)
    assert t.target.entities==old_entities and t.target.facts==old_facts


def test_multihop_aligner_has_trainable_grads():
    t=multi_hop_episode(random.Random(907),hops=2)
    a=RecurrentCrossGraphAligner()
    ss,tt,scores,_=a(t.demonstration,t.target,t.action)
    desired=tt.index(t.alignment[next(x for x in ss if x in t.alignment and x not in t.demonstration.action.args)])
    src=next(x for x in ss if x in t.alignment and x not in t.demonstration.action.args)
    loss=torch.nn.functional.cross_entropy(scores[ss.index(src),:][None],torch.tensor([desired]))
    loss.backward()
    assert a.scorer[0].weight.grad is not None
    assert bool((a.scorer[0].weight.grad.abs()>0).any())


def test_inference_does_not_import_oracle():
    cmd="import sys;import twm_v24.model;assert 'twm.oracle' not in sys.modules"
    r=subprocess.run([sys.executable,'-c',cmd],capture_output=True,text=True,check=True)
    assert r.returncode==0


def test_inference_no_target_candidate_enumeration(v24,monkeypatch):
    import twm_v2.model as v2
    import twm.schema as schema
    def fail(*args,**kw):raise AssertionError('candidate generation forbidden')
    monkeypatch.setattr(v2,'candidate_atoms',fail)
    monkeypatch.setattr(schema,'candidate_atoms',fail)
    t=multi_hop_episode(random.Random(1007),hops=4)
    prediction,ok,_=v24.predict(t.demonstration,t.target,t.action)
    assert ok and prediction.facts==t.truth.facts


def test_symbolic_control_explicit_upper_bound():
    for depth in (1,2,3,4,5,6):
        t=multi_hop_episode(random.Random(depth+2000),hops=depth,distractors=4)
        assert oracle_gated_symbolic_join(t).facts==t.truth.facts
