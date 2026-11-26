import dataclasses
import torch
import pytest
from twm_v70.model import RuleEditor
from twm_v70.world import sample_world,oracle,predict_world,inputs_for_binding,DOMAINS,Atom,Rule,World
from twm_v70.evaluate import load,renamed

@pytest.fixture(scope='module')
def model():
    return load('checkpoints_v70/rule_editor_seed700.pt')

def test_model_outputs_three_decisions(model):
    logits=model(torch.zeros(2,4,2),torch.ones(2,4),torch.ones(2,3))
    assert tuple(logits.shape)==(2,3)

def test_new_unseen_predicate_names(model):
    for seed in range(120012,120024):
        w=sample_world(seed,'novel_symbols',n=8,num_conditions=3)
        assert predict_world(model,w)==oracle(w)

def test_four_conditions_unseen_in_train(model):
    for seed in range(120112,120124):
        w=sample_world(seed,'factory',n=9,num_conditions=4)
        assert predict_world(model,w)==oracle(w)

def test_renumbering_equivariance(model):
    w=sample_world(120201,'magic',n=12,num_conditions=3)
    wr,m=renamed(w)
    got=predict_world(model,wr)
    predicted=frozenset((p,m[u],m[v]) for p,u,v in predict_world(model,w))
    assert got==predicted

def test_effect_counterfactual(model):
    w=sample_world(120310,'novel_symbols',n=6,num_conditions=3)
    wr=dataclasses.replace(w,rule=dataclasses.replace(w.rule,add=not w.rule.add))
    assert predict_world(model,w)==oracle(w)
    assert predict_world(model,wr)==oracle(wr)

def test_support_is_only_explicit_binary_relations():
    # No silent claims for numeric, natural language or 3-free-variable laws.
    w=sample_world(20009,'rooms',n=5,num_conditions=3)
    with pytest.raises((TypeError,ValueError)):
        sample_world(30091,'rooms',n=5,num_conditions=5)
    assert len(DOMAINS['rooms'])==5

def test_raw_atomic_presence_not_conjunction(model):
    w=sample_world(22002,'rooms',n=4,num_conditions=3)
    c,m,e,key=inputs_for_binding(w,w.entities[0],w.entities[1])
    assert c.shape==(4,2)
    assert tuple(m[:3])==(1.,1.,1.)
    assert key[0]==w.rule.effect_predicate

def test_neural_path_does_not_use_oracle(monkeypatch,model):
    import twm_v70.world as world
    def forbidden(*args,**kwargs):raise AssertionError('oracle used in inference')
    monkeypatch.setattr(world,'oracle',forbidden)
    w=sample_world(1828,'factory',n=8,num_conditions=3)
    assert isinstance(world.predict_world(model,w),frozenset)


def test_unsupported_new_variable_rejected(model):
    w=sample_world(5123,'rooms',5,3)
    invalid=dataclasses.replace(w.rule,conditions=(Atom('holds','x','z',True),))
    with pytest.raises(ValueError,match='additional variables'):
        predict_world(model,dataclasses.replace(w,rule=invalid))

def test_unconditional_rule_explicitly_rejected(model):
    w=sample_world(5127,'factory',5,3)
    r=dataclasses.replace(w.rule,conditions=tuple())
    with pytest.raises(ValueError,match='1-4 atomic'):
        predict_world(model,dataclasses.replace(w,rule=r))
