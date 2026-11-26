"""v7.17 graph dependency experiments: correctness boundaries and invariances."""
import inspect
import torch
import pytest
from twm_v711.dense_world import dense_template
from twm_v712.schedules import scheduled_world
from twm_v717.model import EffectDependencyEnergy,structural_observations,load
from twm_v717.inference import predict,diagnose
from twm_v717.train import collect,SCHEDULES
from twm_v78.model import binary_masks

@pytest.fixture(scope='module')
def trained():return load('checkpoints_v717/checkpoint_871.pt')

def world(seed=735):
    t=dense_template(seed,'v717_test',1)
    return scheduled_world(t,t.state,8,'scrambled')

def test_initial_exact_parent_prediction():
    m=EffectDependencyEnergy(width=12);w=world()
    b,n,e,l=m.features(w)
    assert torch.equal(m.energies(b,n,e),b)
    assert m.selection(w)==m.parent.selection(w)

def test_structural_observations_are_symmetric_and_finite():
    m=EffectDependencyEnergy(width=12);w=world(736)
    _,node,edge,loc=m.features(w)
    assert node.shape==(4,12) and edge.shape==(4,4,12)
    assert torch.equal(edge,edge.transpose(0,1))
    assert not edge.diagonal(dim1=0,dim2=1).any()
    assert torch.isfinite(node).all()

def test_trainable_graph_gradients():
    m=EffectDependencyEnergy(width=12);b,n,e,_=m.features(world(737))
    diff=m.energies(b,n,e)[6]-m.energies(b,n,e)[9]
    diff.backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in m.readout.parameters())

def test_trained_scores_and_selections(trained):
    score,loc=trained(world(738))
    assert score.shape==(16,) and torch.isfinite(score).all()
    assert set(trained.selection(world(738))).issubset(set(loc))

def test_parent_frozen_during_training(trained):
    assert all(not p.requires_grad for p in trained.parent.parameters())
    trained.train();assert not trained.parent.training
    trained.eval()

def test_inference_does_not_use_oracle(monkeypatch,trained):
    import twm_v77.world as oracle
    monkeypatch.setattr(oracle,'reference_joint',lambda *_:(_ for _ in ()).throw(AssertionError('reference_joint')))
    monkeypatch.setattr(oracle,'reference_transition',lambda *_:(_ for _ in ()).throw(AssertionError('reference_transition')))
    w=world(740)
    assert predict(trained,w)==diagnose(trained,w)[:2]
    import twm_v717.model as mod,twm_v717.inference as inf
    assert 'reference_joint' not in inspect.getsource(mod)
    assert 'reference_transition' not in inspect.getsource(inf)

def test_candidate_order_invariant_subset_scores(trained):
    b,n,e,_=trained.features(world(741))
    masks=binary_masks(len(n))
    p=torch.tensor([2,0,3,1]);mapping=[]
    for mm in masks:
        old=torch.zeros(len(n));old[p]=mm
        mapping.append(int(((masks==old).all(1)).nonzero()[0,0]))
    mapping=torch.tensor(mapping)
    original=trained.energies(b,n,e)
    permuted=trained.energies(b[mapping],n[p],e[p][:,p])
    assert torch.allclose(original[mapping],permuted,rtol=1e-5,atol=1e-5)

def test_ablation_has_no_edge_messages():
    m=EffectDependencyEnergy(width=12,use_edges=False)
    b,n,e,_=m.features(world(742))
    a=m.energies(b,n,e)
    alt=m.energies(b,n,torch.randn_like(e))
    assert torch.equal(a,alt)

def test_training_rows_from_correct_model_states():
    m=EffectDependencyEnergy(width=12)
    anchors,hards,counts=collect(m,seed=177000,episodes=2,length=5)
    assert anchors and counts['episodes']==2
    assert all(len(r[0])==3 for r in anchors+hards)
    assert 'scrambled_ood' not in SCHEDULES and 'blockmix' not in SCHEDULES

def test_all_saved_variants_load():
    a=load('checkpoints_v717/checkpoint_871.pt')
    b=load('checkpoints_v717/checkpoint_872.pt')
    c=load('checkpoints_v717/checkpoint_873.pt')
    d=load('checkpoints_v717/checkpoint_874.pt')
    assert a.use_edges and b.use_edges and d.use_edges and not c.use_edges
