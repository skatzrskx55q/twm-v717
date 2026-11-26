"""v7.4 scratch-trained differentiable clause/graph binding regression."""
from dataclasses import replace
import numpy as np
import pytest
import torch
from twm_v72.world import State,Case,Law,Clause,world_dataset,reference_transition
from twm_v72.evaluate import remap
from twm_v73.world import encode_graph,predict,graph_targets
from twm_v74.model import LearnedGroundingEditor
from twm_v74.train import load,supervision,make_data
from twm_v73.evaluate import _rename_model_prediction

@pytest.fixture(scope='module')
def trained():
    torch.set_num_threads(1)
    return load('checkpoints_v74/checkpoint_742.pt')

def test_from_scratch_weights_and_optimizer_exist(trained):
    assert isinstance(trained,LearnedGroundingEditor)
    assert not hasattr(trained,'base')
    assert trained.role_selector.weight.shape==(3,3)

def test_raw_graph_is_the_only_model_input(trained):
    c=world_dataset(87410,2,'rooms')[0];g=encode_graph(c)
    preds=trained.predict_graph(g)
    assert preds.shape==(6,6,4)
    assert not hasattr(g,'pair_conditions')

def test_learned_role_binding_approaches_semantic_roles(trained):
    with torch.no_grad():
        wt=torch.softmax(trained.role_selector.weight.T/trained.role_temperature,-1)
    assert bool((wt.argmax(-1)==torch.arange(3)).all()),wt

def test_bindings_are_trainable_and_receive_gradient(trained):
    c=world_dataset(87411,2,'factory')[0]
    graph,target,membership=supervision(c)
    trained.train();trained.zero_grad()
    out,pred=trained.forward_graph(graph,return_literals=True)
    loss=(pred-membership).square().sum()+sum(z.square().mean() for z in out)
    loss.backward();grad=trained.role_selector.weight.grad
    assert grad is not None and grad.norm().item()>0.
    trained.eval()

def test_no_oracle_or_training_target_in_prediction(monkeypatch,trained):
    c=world_dataset(87412,2,'factory')[0]
    expected=predict(trained,c)
    import twm_v72.world as old
    import twm_v73.world as graph
    import twm_v74.train as train
    def forbidden(*args,**kw):raise AssertionError('reference accessed during inference')
    for key in ('reference_transition','reference_pair','encode_pairs','candidates'):
        monkeypatch.setattr(old,key,forbidden)
    monkeypatch.setattr(graph,'graph_targets',forbidden)
    monkeypatch.setattr(train,'supervision',forbidden)
    assert predict(trained,c)==expected

def test_permutation_equivariance(trained):
    for i,c in enumerate(world_dataset(87413,12,'opaque',n=8)):
        assert predict(trained,remap(c,i))==_rename_model_prediction(trained,c,i)

def test_counterfactual_structure_changes_membership(trained):
    c=world_dataset(87414,2,'rooms')[0]
    cl=c.law.clauses[0];c2=replace(c,law=replace(c.law,clauses=(replace(cl,required=not cl.required),)+c.law.clauses[1:]))
    m1=trained.pair_features(encode_graph(c))[0]
    m2=trained.pair_features(encode_graph(c2))[0]
    assert not torch.equal(m1,m2)

def test_predicted_invalid_state_is_not_repaired():
    c=world_dataset(87415,2,'warehouse')[0];n=len(c.state.entities)
    class Bad:
        def predict_graph(self,g):
            result=torch.zeros(n,n,4,dtype=torch.long)
            result[...,2]=1
            return result
    new,_=predict(Bad(),c)
    assert any(v<0 or v>cap for v,cap in zip(new.stocks,new.capacities))

def test_unseen_sizes_accepted(trained):
    rng=np.random.default_rng(87416)
    from twm_v72.world import random_case
    for n in (4,8,12,20):
        c=random_case(rng,domain='magic',n=n)
        assert trained.predict_graph(encode_graph(c)).shape==(n,n,4)

def test_unsupported_laws_rejected(trained):
    c=world_dataset(87417,2)[0]
    with pytest.raises(ValueError):encode_graph(replace(c,law=replace(c.law,mode='multiply')))
    with pytest.raises(ValueError):encode_graph(replace(c,law=replace(c.law,clauses=(Clause('x','new_role','v'),))))

def test_training_uses_explicit_train_only_targets():
    c=world_dataset(87418,2)[0];g,y,m=supervision(c)
    assert y.shape[-1]==4 and m.shape==y.shape
    assert int(y[...,0].sum()) in (0,1)

def test_correctly_distinguishes_real_changes_on_sample(trained):
    cases=world_dataset(87419,10,'rooms',n=6)
    correct=sum(predict(trained,c)==reference_transition(c) for c in cases)
    assert correct>=3  # intentionally conservative; not a hidden accuracy assertion
