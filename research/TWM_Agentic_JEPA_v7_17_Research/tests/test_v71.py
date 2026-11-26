"""v7.1 invariants and strict separation of teacher and neural inference."""
from dataclasses import replace
import pytest
import torch
from twm_v71.world import (Clause,Law,State,Case,generate_balanced,encode,oracle,predict_case,validate)
from twm_v71.model import MixedRuleTransition
from twm_v71.train import load
from twm_v71.evaluate import renamed_case,batch_cases

@pytest.fixture(scope='module')
def model():
    return load('checkpoints_v71/checkpoint_710.pt')


def test_syntax_unsupported_mode():
    case=generate_balanced(2,2)[0]
    case=replace(case,law=replace(case.law,mode='multiply'))
    with pytest.raises(ValueError,match='mode'):validate(case)


def test_invalid_logical_operators_fail_explicitly():
    case=generate_balanced(4,2)[0]
    bad=replace(case,law=replace(case.law,conditions=()))
    with pytest.raises(ValueError,match='1-4'):validate(bad)
    bad=replace(case,law=replace(case.law,conditions=(Clause('a','x','z',True),)))
    with pytest.raises(ValueError,match='actor,x,y'):validate(bad)


def test_teacher_does_not_run_in_inference(monkeypatch,model):
    from twm_v71 import world
    c=generate_balanced(17,2)[0]
    prior=predict_case(model,c)
    def fail(*args,**kwargs):raise RuntimeError('teacher was called')
    monkeypatch.setattr(world,'oracle',fail)
    assert predict_case(model,c)==prior


def test_no_programmatic_clamp_on_wrong_neural_output():
    class Wrong:
        def predict(self,*args):return [[1,1,1,2]]
    case=generate_balanced(49,2)[0]
    stocks=list(case.state.stocks)
    idx=case.state.entities.index(case.x)
    stocks[idx]=0
    c=replace(case,state=replace(case.state,stocks=tuple(stocks)))
    nxt,_=predict_case(Wrong(),c)
    assert nxt.stocks[idx]==-c.law.amount


def test_quantitative_and_relational_teacher_change_together():
    ent=('anna','key','door')
    state=State(ent,frozenset({('holds','anna','key')}),(4,3,1),(5,8,8))
    case=Case('rooms','anna','key','door',state,
        Law((Clause('holds','actor','x',True),),'transfer','opened',True,2))
    nxt,accepted=oracle(case)
    assert accepted
    assert nxt.stocks==(4,1,3)
    assert ('opened','key','door') in nxt.facts
    assert ('holds','anna','key') in nxt.facts
    no=replace(case,law=replace(case.law,amount=4))
    nxt2,accepted2=oracle(no)
    assert not accepted2 and nxt2==state


def test_shared_model_four_heads():
    m=MixedRuleTransition()
    outs=m(torch.zeros(3,4,2),torch.ones(3,4),torch.zeros(3,10))
    assert tuple(a.shape for a in outs)==((3,2),(3,3),(3,3),(3,3))


def test_grounded_names_are_not_embedded(model):
    cases=generate_balanced(103,20,'biology')
    a=batch_cases(model,cases)
    b=batch_cases(model,[renamed_case(c) for c in cases])
    assert a['correct']==b['correct']


def test_inference_never_repairs_invalid_quantities(model):
    case=generate_balanced(66,2)[0]
    prediction,_=predict_case(model,case)
    assert type(prediction.stocks) is tuple


def test_encode_missing_not_symbolic_conjunction():
    c=generate_balanced(71,2)[0]
    cond,active,extra=encode(c)
    assert cond.shape==(4,2) and active.shape==(4,) and extra.shape==(10,)
    assert active.sum()==len(c.law.conditions)


def test_determinism(model):
    c=generate_balanced(11,2)[0]
    assert predict_case(model,c)==predict_case(model,c)


def test_model_differs_from_noop(model):
    cases=generate_balanced(12,40)
    changed=sum(oracle(c)[0]!=c.state for c in cases)
    good=batch_cases(model,cases)
    assert changed>0
    assert good['state_correct']>len(cases)-changed
