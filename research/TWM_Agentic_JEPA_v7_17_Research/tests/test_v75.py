"""v7.5 neural compositional law tests; avoid overclaiming full world-model behavior."""
from dataclasses import replace
import torch
import pytest
from twm_v75.world import (Atom,Gate,Case,State,Law,make_case,leaves,encode,predict,
    reference_transition,HELDOUT_TABLES,TRAIN_TABLES,validate,labels)
from twm_v75.model import CompositionalRuleModel
from twm_v75.train import load
from twm_v75.evaluate import contrastive_tables,negative_controls

@pytest.fixture(scope='module')
def model():
    torch.set_num_threads(1)
    return load('checkpoints_v75/checkpoint_751.pt')

def test_heldout_tables_not_in_training():
    assert set(TRAIN_TABLES).isdisjoint(HELDOUT_TABLES)
    ck=torch.load('checkpoints_v75/checkpoint_751.pt',weights_only=True)
    assert set(map(tuple,ck['train_tables'])).isdisjoint(set(HELDOUT_TABLES))
    assert ck['train_roles']==['actor','u','v']

def test_fourth_role_is_real_new_structure():
    c=make_case(75310,witness=True,depth=2)
    assert any(a.left=='w' or a.right=='w' for a in leaves(c.law.expr))
    assert len(encode(c)[2])==len(c.state.entities)*(len(c.state.entities)-1)*(len(c.state.entities)-2)

def test_deeper_nested_logic_is_accepted(model):
    c=make_case(75311,depth=3,heldout=True,witness=True)
    raw,num,bindings=encode(c)
    assert raw.shape[0]==len(bindings)
    assert raw.shape[1]==10 # selector 2 + depth3 tree 8 leaves
    assert model(raw,num,c.law.expr).shape==(len(bindings),1)

def test_operator_attention_has_nonzero_gradient(model):
    c=make_case(75312,depth=2,heldout=True)
    raw,num,_=encode(c)
    model.zero_grad()
    output=model(raw,num,c.law.expr)
    output.sum().backward()
    g=model.gate_attention[0].weight.grad
    assert g is not None and g.abs().sum().item()>0
    model.eval()

def test_unknown_table_genuinely_changes_predictions(model):
    result=contrastive_tables(model,75313,18)
    assert result['pairs']==18
    assert result['prediction_changed']>=16
    assert result['both_correct']>=10

def test_no_op_and_corrupted_truth_table_controls(model):
    result=negative_controls(model,75314,36)
    assert result['correct_original']>result['correct_noop']
    assert result['correct_original']>result['correct_corrupt_table']

def test_oracle_not_used_in_prediction(monkeypatch,model):
    import twm_v75.world as w
    c=make_case(75315,depth=1)
    before=predict(model,c)
    def fail(*a,**k):raise AssertionError('Oracle accessed in neural inference')
    for key in ('truth','numeric_legal','reference_transition','labels'):
        monkeypatch.setattr(w,key,fail)
    assert predict(model,c)==before

def test_invalid_model_prediction_not_repaired():
    c=make_case(75316,amount=5)
    class Always:
        def __call__(self,raw,num,expr):return torch.ones(len(raw),1)
    got,_=predict(Always(),c)
    assert any(s<0 or s>cap for s,cap in zip(got.stocks,got.capacities))

def test_full_state_prediction_and_teacher_are_different_functions(model):
    c=make_case(75317)
    a=reference_transition(c);b=predict(model,c)
    assert isinstance(a,tuple) and isinstance(b,tuple)
    assert len(b[0].stocks)==len(c.state.entities)
    assert a[0].entities==b[0].entities

def test_renaming_entities_equivariant(model):
    c=make_case(75318,depth=2,witness=True)
    original,event=predict(model,c)
    entities=c.state.entities;permutation=[3,0,5,1,4,2]
    mapping={name:f'new_{i}' for i,name in enumerate(entities)}
    mapping[c.actor]='renamed_actor'
    def rename_fact(f):return f[0],mapping[f[1]],mapping[f[2]]
    s=replace(c.state,entities=tuple(mapping[entities[i]] for i in permutation),
              stocks=tuple(c.state.stocks[i] for i in permutation),capacities=tuple(c.state.capacities[i] for i in permutation),
              facts=frozenset(rename_fact(f) for f in c.state.facts))
    cc=replace(c,actor=mapping[c.actor],state=s)
    new,new_event=predict(model,cc)
    expected=State(s.entities,frozenset(rename_fact(f) for f in original.facts),
                   tuple(original.stocks[i] for i in permutation),s.capacities)
    assert new==expected and new_event==event

def test_unsupported_role_and_truth_table_rejected():
    c=make_case(75319)
    with pytest.raises(ValueError):validate(replace(c,law=replace(c.law,expr=Atom('p','unknown','u'))))
    with pytest.raises(ValueError):validate(replace(c,law=replace(c.law,expr=Gate((1.,0.,0.),Atom('p','u','v'),Atom('p','v','u')))))

def test_truth_annotations_only_training():
    c=make_case(75320,witness=True,depth=2)
    raw,num,expr,yes,logical,legal=labels(c)
    assert yes.shape==logical.shape==legal.shape
    assert torch.all(yes<=logical) and torch.all(yes<=legal)
