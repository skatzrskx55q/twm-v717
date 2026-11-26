"""v6.3 neural joint-state experimental invariants and strict regressions."""
import ast
from dataclasses import replace
from pathlib import Path
import numpy as np
import pytest
import torch
from torch import nn
from twm_v61.world import NumericWorld,NumericAction,NumericLaw,permute,read_features
from twm_v61.scenarios import sample
from twm_v63.world import JointLaw,check,PREDICATES
from twm_v63.teacher import reference_next
from twm_v63.inference import pair_arrays,predict
from twm_v63.evaluate import load,score,exact_world
from twm_v63.train import make_cases

@pytest.fixture(scope='module')
def model():
    torch.set_num_threads(1)
    return load('checkpoints_v63/joint_seed92.pt')


def specimen():
    w=NumericWorld((6,3,2,0),(10,10,10,10),frozenset({(0,1)}),
                   frozenset({(1,2)}),frozenset({(0,2)}))
    a=NumericAction(0,1,2,2,'transfer')
    return w,a,JointLaw(NumericLaw(True,True,True),'move_owner')


def test_teacher_joint_numeric_and_relational_changes():
    w,a,l=specimen()
    gold,event=reference_next(w,a,l)
    assert event
    assert gold.stocks==(6,1,4,0)
    assert (0,1) not in gold.owns and (0,2) in gold.owns
    assert gold.links==w.links and gold.nearby==w.nearby


def test_teacher_rejected_action_changes_nothing():
    w,a,l=specimen()
    a=replace(a,amount=6)
    out,event=reference_next(w,a,l)
    assert not event and out==w


def test_unknown_law_explicitly_rejected():
    w,a,l=specimen()
    with pytest.raises(ValueError,match='mode'):
        check(w,a,replace(l,relation_mode='teleport_everything'))


def test_model_heads_share_object_embedding(model):
    w,a,l=specimen()
    x=torch.from_numpy(read_features(w,a,l.numeric))
    idx,ex,pairs=pair_arrays(w,a,l)
    signs,mag=model.numeric_outputs(x)
    edges=model.edge_logits(x,torch.from_numpy(idx),torch.from_numpy(ex))
    assert signs.shape==(4,3) and mag.shape==(4,)
    assert edges.shape==(3*4*4,3)
    assert model.event_logits(x[:1]).shape==(1,2)


def test_no_symbolic_transition_or_teacher_in_runtime():
    for relative in ('twm_v63/model.py','twm_v63/inference.py','twm_v63/world.py'):
        src=Path(relative).read_text()
        imports=[node.module or '' for node in ast.walk(ast.parse(src))
                 if isinstance(node,ast.ImportFrom)]
        assert not any('teacher' in imp for imp in imports)
        assert 'reference_next(' not in src
        assert 'twm_v61.teacher' not in src


def test_full_state_permutation_equivariance(model):
    w,a,l=specimen()
    p=[3,1,0,2]
    w2,a2=permute(w,a,p)
    one=predict(model,w,a,l)
    two=predict(model,w2,a2,l)
    expect,_=permute(one,a,p)
    assert exact_world(expect,two)


def test_training_input_does_not_include_gold_change():
    w,a,l=specimen()
    from twm_v63.inference import pair_arrays
    _,features,_=pair_arrays(w,a,l)
    assert features.shape[1]==15
    assert features[:,0].sum()==len(w.owns)+len(w.links)+len(w.nearby)


def test_parent_numeric_states_still_predict(model):
    batch=make_cases(630001,30,nlo=4,nhi=10)
    r=score(model,batch)
    assert r['numeric_exact']>=27 and r['full_exact']>=20
    assert r['positive_relation_worlds']>0


def test_unseen_amount_six_joint_evaluation(model):
    batch=make_cases(630221,25,nlo=6,nhi=12,amountlo=6,amounthi=6)
    r=score(model,batch)
    assert r['full_exact']>=20


class AdversarialNet(nn.Module):
    def __init__(self):
        super().__init__();self.dummy=nn.Parameter(torch.zeros(()))
    def numeric_outputs(self,x):
        sign=x.new_tensor([-5.,-5.,5.]).repeat(len(x),1)
        return sign,x.new_full((len(x),),6)
    def event_logits(self,x):return x.new_tensor([[-3.,3.]]).repeat(len(x),1)
    def edge_logits(self,x,p,e):
        return x.new_tensor([-4.,4.,-4.]).repeat(len(p),1)


def test_wrong_neural_forecasts_are_not_symbolically_repaired():
    w,a,l=specimen()
    predicted=predict(AdversarialNet(),w,a,l)
    assert predicted.stocks[0]>w.capacities[0]
    assert len(predicted.owns)>len(w.owns)
    assert (3,3) in predicted.owns  # a nonsensical hallucination remains visible
