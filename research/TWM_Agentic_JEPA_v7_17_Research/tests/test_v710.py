"""v7.10: neural joint resource/relation subset selection & boundary audits."""
import inspect
from dataclasses import replace
import pytest
import torch
from twm_v77.world import make_case,write_joint
from twm_v710.model import relation_context,JointConsistencyEnergy
from twm_v710.load import load
from twm_v710.inference import diagnose,select
from twm_v710.evaluate import permutation,rollout

@pytest.fixture(scope='module')
def trained():return load('checkpoints_v710/checkpoint_801.pt')

@pytest.mark.parametrize('seed',[801,802,803])
def test_checkpoint_loads_and_frozen_parent(seed):
    model=load(f'checkpoints_v710/checkpoint_{seed}.pt')
    scores,loc=model(make_case(801,'relation_conflict'))
    assert scores.shape==(2**len(loc),)
    assert bool(torch.isfinite(scores).all())
    assert all(not p.requires_grad for p in model.parent.parameters())

def test_subset_relational_features_have_both_opposing_writes(trained):
    world=make_case(803,'relation_conflict')
    *_,rel,loc=trained.features(world)
    assert rel.shape==(2**len(loc),len(set((world.proposals[j].law.effect_predicate,
        list(__import__('twm_v75.world',fromlist=['enumerate_bindings']).enumerate_bindings(
           __import__('twm_v76.world',fromlist=['single_cases']).single_cases(world)[j]))[k][0],
        list(__import__('twm_v75.world',fromlist=['enumerate_bindings']).enumerate_bindings(
           __import__('twm_v76.world',fromlist=['single_cases']).single_cases(world)[j]))[k][1]) for j,k in loc)),12)
    assert torch.count_nonzero(rel[0,:,:2])==0
    assert bool(((rel[:,:,0]>0)&(rel[:,:,1]>0)).any())


def test_relational_group_respects_keys_and_fact_state(trained):
    world=make_case(804,'relation_conflict')
    f=trained.features(world)[4]
    assert len(f)>1
    # Baseline fact existence belongs to input representation only.
    key=f[0,:,8]
    assert torch.all(key==f[-1,:,8])


def test_relation_model_affects_energy(trained):
    w=make_case(805,'relation_conflict')
    x,p,prior,res,rel,loc=trained.features(w)
    a=trained.energies(x,p,prior,res,rel)
    perturbed=rel.clone();perturbed[...,0]+=4.;perturbed[...,1]+=2.
    b=trained.energies(x,p,prior,res,perturbed)
    assert not torch.allclose(a,b,atol=1e-5)


def test_trainable_cross_gradients(trained):
    from twm_v77.world import reference_joint
    w=make_case(806,'relation_conflict')
    x,p,prior,res,rel,loc=trained.features(w)
    target=set(reference_joint(w))
    label=sum(1<<i for i,item in enumerate(loc) if item in target)
    loss=torch.nn.functional.cross_entropy(trained.energies(x,p,prior,res,rel)[None],torch.tensor([label]))
    trained.zero_grad();loss.backward()
    assert any(p.grad is not None and float(p.grad.abs().sum())>0 for p in trained.cross_net.parameters())
    assert all(p.grad is None for p in trained.parent.parameters())


def test_no_teacher_or_programmatic_repair_at_inference(monkeypatch,trained):
    import twm_v77.world as teacher
    def blocked(*args,**kwargs):raise RuntimeError('teacher cannot run during inference')
    monkeypatch.setattr(teacher,'reference_joint',blocked)
    monkeypatch.setattr(teacher,'reference_transition',blocked)
    w=make_case(807,'mixed')
    got=diagnose(trained,w)
    assert isinstance(got[1],bool)
    assert len(got[0].stocks)==len(w.state.stocks)
    import twm_v710.inference as inference
    src=inspect.getsource(inference)
    assert 'reference_joint' not in src and 'numeric_legal' not in src
    assert 'clamp(' not in src


def test_serializer_does_not_repair_invalid_selections():
    w=make_case(919,'resource_conflict')
    all_laws=tuple((j,0) for j in range(len(w.proposals)))
    state,_,diag=write_joint(w,all_laws)
    assert diag['edits']==len(w.proposals)
    assert write_joint(w,all_laws)[0]==state


def test_ablated_model_has_no_specific_relation_features():
    m=load('checkpoints_v710/checkpoint_803.pt')
    assert not m.relation_features
    assert bool(torch.isfinite(m(make_case(810,'relation_conflict'))[0]).all())


def test_permutation_of_objects(trained):
    assert permutation(trained,11002900,count=6)['equivariant']==6


def test_long_trajectory_reports_real_changes(trained):
    res=rollout(trained,11001000,45)
    assert res['executed']<=45
    assert 0<=res['teacher_state_change_steps']<=res['executed']
    assert 0<=res['exact_change_steps']<=res['teacher_state_change_steps']
    assert res['invalid_numeric_stop'] or res['executed']==45


def test_five_rule_ood(trained):
    w=make_case(811,'mixed',laws=5)
    scores,loc=trained(w)
    assert scores.shape==(32,)
    assert isinstance(select(trained,w),tuple)


def test_unchanged_world_when_selection_empty():
    w=make_case(812,'none')
    state,yes,detail=write_joint(w,())
    assert state==w.state and yes is False
    assert detail['invalid_numeric'] is False
    assert detail['opposed_relations']==0
