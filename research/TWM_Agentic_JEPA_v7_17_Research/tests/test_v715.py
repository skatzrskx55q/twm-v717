"""v7.15 interaction-hypergraph tests: equivariance and inference boundary."""
import inspect
import pytest
import torch
from twm_v711.dense_world import dense_template
from twm_v712.schedules import scheduled_world
from twm_v78.model import binary_masks
from twm_v77.world import write_joint
from twm_v715.model import EffectInteractionEnergy, load
from twm_v715.inference import diagnose, predict
from twm_v715.train import mine

@pytest.fixture(scope='module')
def fitted():
    return load('checkpoints_v715/checkpoint_851.pt')

def sample_world(seed=19001):
    t=dense_template(seed,'v715_test',1)
    return scheduled_world(t,t.state,7,'scrambled')

def test_zero_initialized_hypergraph_matches_parent():
    m=EffectInteractionEnergy('checkpoints_v714/checkpoint_842.pt',width=16,triples=True)
    f=m.features(sample_world())
    with torch.no_grad():
        a=m.energies(*f[:6]); b=m.backbone.energies(*f[:6])
    assert torch.equal(a,b)

def test_finite_complete_subset_energy(fitted):
    scores,loc=fitted(sample_world())
    assert len(loc)==4
    assert scores.shape==(16,)
    assert torch.isfinite(scores).all()

def test_backbone_frozen_and_residual_trainable(fitted):
    assert all(not p.requires_grad for p in fitted.backbone.parameters())
    assert any(p.requires_grad for p in fitted.triple.parameters())
    assert any(p.requires_grad for p in fitted.pair.parameters())

def test_train_keeps_parent_in_eval_mode(fitted):
    fitted.train()
    assert not fitted.backbone.training
    fitted.eval()

def test_subset_scores_are_equivariant_to_candidate_order(fitted):
    f=fitted.features(sample_world(19002))
    base,res,rel,x,p,prior,loc=f
    n=len(loc); masks=binary_masks(n)
    perm=torch.tensor([2,0,3,1])
    old_indices=[]
    for new_mask in masks:
        old_mask=torch.zeros(n)
        old_mask[perm]=new_mask
        old_indices.append(int((masks==old_mask).all(dim=1).nonzero()[0]))
    old_indices=torch.tensor(old_indices)
    permuted=(base[old_indices],res[old_indices],rel[old_indices],
              x[perm],p[perm][:,perm],prior[perm])
    with torch.no_grad():
        old=fitted.energies(base,res,rel,x,p,prior)
        new=fitted.energies(*permuted)
    assert torch.allclose(new,old[old_indices],atol=1e-5,rtol=1e-5)

def test_teacher_not_called_at_inference(monkeypatch,fitted):
    import twm_v77.world as oracle
    def forbidden(*a,**k): raise AssertionError('teacher called during inference')
    monkeypatch.setattr(oracle,'reference_joint',forbidden)
    monkeypatch.setattr(oracle,'reference_transition',forbidden)
    w=sample_world(19003)
    assert predict(fitted,w)==diagnose(fitted,w)[:2]
    import twm_v715.model as model_module, twm_v715.inference as inference_module
    assert 'reference_joint' not in inspect.getsource(model_module)
    assert 'reference_transition' not in inspect.getsource(inference_module)

def test_selected_effects_are_written_without_repair():
    w=sample_world(19004)
    state,yes,diag=write_joint(w,((0,0),(1,0),(2,0),(3,0)))
    assert yes is True
    assert diag['edits']==4
    assert len(state.stocks)==len(w.state.stocks)

def test_checkpoint_triple_and_pair_only_configs():
    triple=load('checkpoints_v715/checkpoint_851.pt')
    pair=load('checkpoints_v715/checkpoint_853.pt')
    assert triple.triples is True
    assert pair.triples is False
    assert triple.width==pair.width

def test_first_error_mining_uses_requested_training_schedules(fitted):
    hard,anchors,stats=mine(fitted,seed=19020,episodes=3,length=6,
                            schedules=('scrambled','crossmix'))
    assert stats['episodes']==3
    assert stats['schedules']==['scrambled','crossmix']
    assert stats['anchor_states']>=3
    assert all(len(row[9])<=4 for row in hard+anchors)

def test_inference_selects_only_declared_candidates(fitted):
    w=sample_world(19005)
    selected=fitted.selection(w)
    _,loc=fitted(w)
    assert all(v in loc for v in selected)
    assert len(selected)<=len(loc)
