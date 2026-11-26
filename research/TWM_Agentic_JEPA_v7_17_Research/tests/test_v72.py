"""v7.2: candidate entity address learning and oracle separation."""
from dataclasses import replace
import numpy as np
import pytest
import torch
from twm_v72.world import (Case,Clause,Law,State,random_case,world_dataset,
                           encode_pairs,reference_transition,reference_pair,predict,candidates)
from twm_v72.model import CandidateEditor
from twm_v72.train import load
from twm_v72.evaluate import remap,remap_prediction,build_rollout

@pytest.fixture(scope='module')
def model():
    return load('checkpoints_v72/checkpoint_722.pt')

def test_candidate_space_includes_unmentioned_entities():
    c=world_dataset(11,2,'rooms',n=7)[0]
    assert not hasattr(c,'x') and not hasattr(c,'y')
    assert len(candidates(c))==7*6
    cond,mask,extra,pairs=encode_pairs(c)
    assert cond.shape==(42,4,2) and extra.shape==(42,11)


def test_no_reference_oracle_in_inference(model,monkeypatch):
    from twm_v72 import world
    c=world_dataset(23,2)[0]
    before=predict(model,c)
    def blocked(*args,**kwargs):raise AssertionError('No reference allowed in inference')
    monkeypatch.setattr(world,'reference_pair',blocked)
    monkeypatch.setattr(world,'reference_transition',blocked)
    assert predict(model,c)==before


def test_unsupported_logic_is_explicit():
    c=world_dataset(44,2)[0]
    for law in (replace(c.law,mode='multiply'), replace(c.law,clauses=(Clause('p','w','u'),)),
                replace(c.law,clauses=(Clause('p','actor','u'),)*5)):
        with pytest.raises(ValueError):encode_pairs(replace(c,law=law))


def test_model_cannot_hide_invalid_edits():
    class WrongModel:
        def predict(self,x,m,z):return [[1,1,1,0] for _ in range(len(z))]
    c=world_dataset(42,2)[0]
    got,_=predict(WrongModel(),c)
    assert any(q<0 or q>cap for q,cap in zip(got.stocks,got.capacities))


def test_independent_roles_and_symbolic_renaming(model):
    for i,c in enumerate(world_dataset(51,20,'opaque',n=9)):
        assert predict(model,remap(c,i))==remap_prediction(model,c,i)


def test_two_distinct_pairs_have_distinct_effects(model):
    actor='Anna';ents=('key1','door1','key2','door2','distractor')
    facts={('holds',actor,'key1'),('holds',actor,'key2'),
           ('near',actor,'door1'),('near',actor,'door2'),
           ('fits','key1','door1'),('fits','key2','door2')}
    s=State(ents,frozenset(facts),(6,1,6,1,4),(12,12,12,12,12))
    law=Law((Clause('holds','actor','u'),Clause('near','actor','v'),Clause('fits','u','v')),
            'transfer',2,'opened',True)
    c=Case('rooms',actor,s,law)
    truth,_=reference_transition(c);got,_=predict(model,c)
    assert ('opened','key1','door1') in truth.facts
    assert ('opened','key2','door2') in truth.facts
    assert sum(reference_pair(c,u,v)[0] for u,v in candidates(c))==2
    assert got==truth


def test_independent_conditions_without_pair_edge(model):
    actor='Anna';ents=('key1','door1','decoy','extra')
    facts={('holds',actor,'key1'),('near',actor,'door1')}
    s=State(ents,frozenset(facts),(7,1,2,2),(12,12,12,12))
    law=Law((Clause('holds','actor','u'),Clause('near','actor','v')),
            'transfer',2,'opened',True)
    c=Case('rooms',actor,s,law)
    assert reference_transition(c)==predict(model,c)


def test_counterfactual_effect_changes_actual_address(model):
    c=world_dataset(165,20,'rooms',n=8)[0]
    for c in world_dataset(165,20,'rooms',n=8):
        if reference_transition(c)[1]:break
    s=replace(c.state,facts=frozenset(f for f in c.state.facts if f[0]!=c.law.effect_predicate))
    c=replace(c,state=s,law=replace(c.law,relation_add=True,reverse_effect=False))
    alt=replace(c,law=replace(c.law,reverse_effect=True))
    assert reference_transition(c)[0] != reference_transition(alt)[0]
    assert reference_transition(c)==predict(model,c)
    assert reference_transition(alt)==predict(model,alt)


def test_batch_runs_multiple_sizes(model):
    for n in (5,8,12):
        cs=world_dataset(700+n,10,'magic',n=n)
        assert len(cs)==10
        for c in cs:
            s,event=predict(model,c)
            assert len(s.stocks)==n and isinstance(event,bool)


def test_autonomous_history_uses_model_state(model,monkeypatch):
    from twm_v72 import world
    actor,state,laws=build_rollout(7480,length=6,n_pairs=1)
    def blocked(*args,**kwargs):raise AssertionError('oracle called')
    monkeypatch.setattr(world,'reference_pair',blocked)
    monkeypatch.setattr(world,'reference_transition',blocked)
    for law in laws:
        state,_=predict(model,Case('rooms',actor,state,law))
    assert isinstance(state,State)
