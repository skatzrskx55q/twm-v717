"""v7.16: teacher-free neural inference, counterfactual training, diagnostics."""
import inspect
import pytest
import torch
from twm_v716.model import CounterfactualEffectCritic,load
from twm_v716.inference import predict,diagnose
from twm_v716.train import collect,TRAIN_SCHEDULES
from twm_v716.diagnostics import first_failure,summarize
from twm_v711.dense_world import dense_template
from twm_v712.schedules import scheduled_world
from twm_v78.model import binary_masks

@pytest.fixture(scope='module')
def trained():
    return load('checkpoints_v716/checkpoint_861.pt')

def world(seed=7601):
    t=dense_template(seed,'v716_test',1)
    return scheduled_world(t,t.state,3,'scrambled')

def test_initial_neural_residual_is_exactly_parent():
    model=CounterfactualEffectCritic(width=16)
    feature=model.features(world())
    with torch.no_grad():
        assert torch.equal(model.energies(*feature[:5]),feature[0])

def test_trained_scores_and_locations(trained):
    scores,locations=trained(world())
    assert scores.shape==(16,)
    assert len(locations)==4
    assert torch.isfinite(scores).all()

def test_frozen_predecessor_and_trainable_heads(trained):
    assert all(not p.requires_grad for p in trained.parent.parameters())
    assert any(p.requires_grad for p in trained.context.parameters())
    trained.train()
    assert not trained.parent.training
    trained.eval()

def test_genuine_gradient_through_counterfactual_scoring():
    m=CounterfactualEffectCritic(width=12)
    row=m.features(world(7602))
    scores=m.energies(*row[:5]);loss=scores[3]-scores[6]
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in m.context.parameters())

def test_teacher_not_invoked_at_inference(monkeypatch,trained):
    import twm_v77.world as oracle
    def forbidden(*a,**k):raise AssertionError('teacher invoked during inference')
    monkeypatch.setattr(oracle,'reference_joint',forbidden)
    monkeypatch.setattr(oracle,'reference_transition',forbidden)
    w=world(7603)
    assert predict(trained,w)==diagnose(trained,w)[:2]
    import twm_v716.model as module
    import twm_v716.inference as infer
    assert 'reference_joint' not in inspect.getsource(module)
    assert 'reference_transition' not in inspect.getsource(infer)

def test_selection_is_declared_candidate_subset(trained):
    w=world(7604);choices=trained.selection(w)
    _,loc=trained(w)
    assert all(c in loc for c in choices)
    assert len(choices)<=len(loc)

def test_effect_candidates_are_permutation_equivariant(trained):
    base,res,rel,x,prior,loc=trained.features(world(7605))
    masks=binary_masks(len(loc))
    perm=torch.tensor([2,0,3,1]);map_indices=[]
    for new_mask in masks:
        old_mask=torch.zeros(len(loc));old_mask[perm]=new_mask
        map_indices.append(int(torch.nonzero((masks==old_mask).all(1))[0].item()))
    mapping=torch.tensor(map_indices)
    before=trained.energies(base,res,rel,x,prior)
    after=trained.energies(base[mapping],res[mapping],rel[mapping],x[perm],prior[perm])
    assert torch.allclose(before[mapping],after,atol=1e-5,rtol=1e-5)

def test_hard_example_collection_uses_training_schedules(trained):
    rows,counts=collect(trained,seed=999400,episodes=3,length=6)
    assert rows
    assert sum(counts.values())>=0
    assert 'scrambled_ood' not in TRAIN_SCHEDULES
    assert 'blockmix' not in TRAIN_SCHEDULES
    assert all(len(r[0])==5 and r[3] in ('anchor','hard','self_state') for r in rows)

def test_first_error_report_has_full_attribution(trained):
    row=first_failure(trained,seed=777900,schedule='scrambled_ood',length=6)
    assert row['first_error'] is None or 1<=row['first_error']<=6
    assert row['reason'] in ('omission','extra','both','state_only','complete')
    assert 0<=row['exact_steps']<=6
    s=summarize([row]);assert s['episodes']==1
    assert 0<=s['complete']<=1

def test_three_checkpoint_load_configs():
    a=load('checkpoints_v716/checkpoint_861.pt')
    b=load('checkpoints_v716/checkpoint_862.pt')
    c=load('checkpoints_v716/checkpoint_863.pt')
    assert a.parent_path.endswith('checkpoint_851.pt')
    assert b.parent_path.endswith('checkpoint_852.pt')
    assert c.width==40
