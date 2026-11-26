"""Tests for diverse-schedule v7.12 and neural-only inference boundary."""
from dataclasses import replace
import inspect
import pytest
import torch
from twm_v711.dense_world import dense_template
from twm_v712.schedules import action_at,scheduled_world,TRAIN_SCHEDULES,TEST_ONLY_SCHEDULES
from twm_v712.model import ScheduleRobustEnergy,load
from twm_v712.inference import diagnose,predict
from twm_v712.evaluate import trajectory
from twm_v77.world import write_joint

@pytest.mark.parametrize('schedule',TRAIN_SCHEDULES+TEST_ONLY_SCHEDULES)
def test_schedule_is_state_independent(schedule):
    temp=dense_template(99912)
    altered=replace(temp.state,stocks=tuple(s+1 for s in temp.state.stocks))
    a=scheduled_world(temp,temp.state,8,schedule)
    b=scheduled_world(temp,altered,8,schedule)
    assert a.proposals==b.proposals and a.state!=b.state
    assert len(a.proposals)==4

@pytest.mark.parametrize('schedule',TEST_ONLY_SCHEDULES)
def test_heldout_schedule_is_deterministic(schedule):
    w=dense_template(99881)
    assert all(action_at(w,t,schedule)==action_at(w,t,schedule) for t in range(12))

@pytest.fixture(scope='module')
def fitted():return load('checkpoints_v712/checkpoint_821.pt')

def test_weight_loading_parent_freeze(fitted):
    assert all(not p.requires_grad for p in fitted.backbone.parent.parameters())
    assert any(p.requires_grad for p in fitted.extra.parameters())
    w=dense_template(99884);scores,loc=fitted(scheduled_world(w,w.state,0,'scrambled'))
    assert len(scores)==2**len(loc) and torch.isfinite(scores).all()

def test_no_reference_in_inference(monkeypatch,fitted):
    import twm_v77.world as oracle
    monkeypatch.setattr(oracle,'reference_transition',lambda *args,**kwargs: (_ for _ in ()).throw(AssertionError('oracle in inference')))
    monkeypatch.setattr(oracle,'reference_joint',lambda *args,**kwargs: (_ for _ in ()).throw(AssertionError('oracle in inference')))
    w=dense_template(99885);case=scheduled_world(w,w.state,3,'crossmix')
    assert predict(fitted,case)==diagnose(fitted,case)[:2]
    import twm_v712.inference as inf
    assert 'reference_joint(' not in inspect.getsource(inf)
    assert 'reference_transition(' not in inspect.getsource(inf)

def test_errors_not_repaired():
    w=dense_template(99779);w=scheduled_world(w,w.state,2,'standard')
    outcome=write_joint(w,tuple((j,0) for j in range(4)))
    assert outcome[2]['edits']==4  # may be wrong; no filtering


def test_future_gradient_through_new_scores(fitted):
    from twm_v712.train import record
    w=dense_template(99889);w=scheduled_world(w,w.state,9,'scrambled')
    a,r,rel,y=record(fitted,w);fitted.zero_grad()
    torch.nn.functional.cross_entropy(fitted.energies(a,r,rel)[None],torch.tensor([y])).backward()
    assert sum(float(p.grad.abs().sum()) for p in fitted.extra.parameters() if p.grad is not None)>0


def test_full_trajectory_reports_change_density(fitted):
    row=trajectory(fitted,1777701,45,2,'scrambled_ood')
    assert row['executed']<=45
    assert 0<=row['exact_change_steps']<=row['reference_changes']
    assert row['completed']==(row['first_error'] is None and row['executed']==45)

def test_train_test_schedule_families_separate():
    assert set(TRAIN_SCHEDULES).isdisjoint(TEST_ONLY_SCHEDULES)
    assert 'scrambled_ood' in TEST_ONLY_SCHEDULES


def test_onpolicy_labels_take_the_model_generated_state(monkeypatch,fitted):
    import twm_v712.train as training
    captured=[]
    def record_fake(model,world):
        captured.append(world.state.stocks)
        return (torch.zeros(16),torch.zeros(16,4,7),torch.zeros(16,1,12),0)
    def diagnosis(parent,world):
        return replace(world.state,stocks=tuple(s+1 for s in world.state.stocks)),True,dict(invalid_numeric=False,opposed_relations=0)
    monkeypatch.setattr(training,'record',record_fake)
    monkeypatch.setattr(training,'baseline_diagnose',diagnosis)
    rows,stats=training.collect(fitted,999821,episodes=1,length=3,schedules=('scrambled',),self_rollout=True)
    assert len(rows)==3
    assert captured[1][0]==captured[0][0]+1
    assert stats['examples']==3


def test_full_teacher_activity_after_neural_stop(fitted):
    # Teacher state is continued independently for honest density accounting.
    row=trajectory(fitted,1800000,90,1,'scrambled_ood')
    assert row['reference_changes']<=90
    if row['executed']<90:
        assert row['first_error'] is not None
    assert row['reference_changes']>=row['exact_change_steps']
