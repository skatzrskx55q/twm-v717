"""v7.3 graph-native input, learned node messages, and explicit oracle separation."""
from dataclasses import replace
import numpy as np
import pytest
import torch
from twm_v72.world import (world_dataset,random_case,reference_transition,encode_pairs,
                           State,Law,Clause,Case)
from twm_v72.train import load as load72
from twm_v72.evaluate import remap
from twm_v73.world import encode_graph,graph_targets,predict
from twm_v73.model import ObjectGraphEditor
from twm_v73.train import load,NoMessageEditor
from twm_v73.evaluate import _rename_model_prediction

@pytest.fixture(scope='module')
def parent():
    return ObjectGraphEditor().load_base(load72('checkpoints_v72/checkpoint_722.pt')).eval()

@pytest.fixture(scope='module')
def trained():
    return load('checkpoints_v73/checkpoint_731.pt')

def test_graph_adapter_supplies_only_unbound_relations():
    c=world_dataset(743,2,'rooms',n=8)[0];g=encode_graph(c)
    assert g.nodes.shape==(9,3)
    assert g.relations.shape==(4,9,9)
    assert g.effect_edges.shape==(9,9)
    assert g.clauses.shape==(4,3)
    assert g.rule.shape==(8,)
    assert not hasattr(g,'pairs') and not hasattr(g,'pair_conditions')

def test_unknown_names_do_not_change_graph_encoding():
    c=world_dataset(744,2,'opaque',n=8)[0]
    x=encode_graph(c)
    s=replace(c.state,entities=tuple('different_'+str(i) for i in range(8)))
    old=c.state.entities;new=s.entities
    m=dict(zip(old,new));m[c.actor]='external-actor'
    cc=replace(c,actor='external-actor',state=replace(s,facts=frozenset((p,m[u],m[v]) for p,u,v in c.state.facts)))
    z=encode_graph(cc)
    assert all(torch.equal(getattr(x,k),getattr(z,k)) for k in x.__dataclass_fields__)

def test_parity_with_v72_before_learning(parent):
    for c in world_dataset(745,12,'magic',n=9):
        from twm_v72.world import predict as old_predict
        assert predict(parent,c)==old_predict(parent.base,c)

def test_reference_is_never_called_in_graph_predict(trained,monkeypatch):
    from twm_v72 import world as w72
    case=world_dataset(747,2,'factory')[0]
    expectation=predict(trained,case)
    for fname in ('encode_pairs','reference_pair','reference_transition','candidates'):
        monkeypatch.setattr(w72,fname,lambda *a,**kw: (_ for _ in ()).throw(AssertionError('reference/old candidate adaptor called')))
    assert predict(trained,case)==expectation

def test_graph_exposes_atomic_truth_without_evaluating_conjunction():
    c=world_dataset(748,2,'rooms')[0]
    g=encode_graph(c)
    assert set(g.relations.unique().tolist()) <= {0.,1.}
    assert not hasattr(g,'allowed') and not hasattr(g,'event')

def test_graph_targets_only_training():
    c=world_dataset(749,2,'rooms')[0]
    y=graph_targets(c)
    assert y.shape==(6,6,4)
    assert torch.equal(torch.unique(y[:,:,0]),torch.tensor([0,1])) or y[:,:,0].sum()==0

def test_permutation_equivariance(trained):
    for i,c in enumerate(world_dataset(750,16,'opaque',n=10)):
        assert predict(trained,remap(c,i))==_rename_model_prediction(trained,c,i)

def test_inference_handles_various_graph_sizes(trained):
    rng=np.random.default_rng(752)
    for n in (4,8,12,20,40):
        c=random_case(rng,domain='magic',n=n,clauses=3)
        g=encode_graph(c)
        assert trained.predict_graph(g).shape==(n,n,4)
        state,event=predict(trained,c)
        assert len(state.stocks)==n and isinstance(event,bool)

def test_unsupported_laws_rejected():
    c=world_dataset(753,2)[0]
    with pytest.raises(ValueError):encode_graph(replace(c,law=replace(c.law,mode='multiply')))
    with pytest.raises(ValueError):encode_graph(replace(c,law=replace(c.law,clauses=(Clause('foo','bad_role','v'),))))

def test_invalid_neural_effects_not_repaired():
    c=world_dataset(754,2)[0]
    n=len(c.state.entities)
    class Wrong:
        def predict_graph(self,_):
            x=torch.zeros(n,n,4,dtype=torch.long)
            x[...,0]=1;x[...,2]=1
            return x
    next_state,_=predict(Wrong(),c)
    assert any(v<0 or v>cap for v,cap in zip(next_state.stocks,next_state.capacities))

def test_graph_message_branch_receives_training_gradient(trained):
    from twm_v73.train import loss_one
    c=world_dataset(755,2,'rooms')[0]
    trained.train();trained.zero_grad()
    loss=loss_one(trained.forward_graph(encode_graph(c)),graph_targets(c))
    loss.backward()
    gradient=trained.node_embed[0].weight.grad
    assert gradient is not None and gradient.abs().sum().item()>0
    trained.eval()

def test_graph_message_ablation_is_possible(trained):
    c=world_dataset(756,2)[0]
    a=trained.object_context(encode_graph(c))
    trained.object_context=NoMessageEditor.object_context.__get__(trained,type(trained))
    b=trained.object_context(encode_graph(c))
    assert not torch.allclose(a,b)

def test_checkpoints_reproducible():
    for seed in (731,732,733,734):
        m=load('checkpoints_v73/checkpoint_'+str(seed)+'.pt')
        c=world_dataset(757,2,'factory')[0]
        assert predict(m,c)==predict(m,c)

def test_original_v72_checkpoint_remains_untouched(parent):
    ck=load72('checkpoints_v72/checkpoint_722.pt')
    for p,q in zip(parent.base.parameters(),ck.parameters()):assert torch.equal(p,q)
