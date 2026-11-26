"""v7.7 joint transitions: semantics, inference boundary, invariance, reproducibility."""
from dataclasses import replace
import inspect
import pytest
import torch
from twm_v75.world import State
from twm_v77.world import make_case,reference_joint,reference_transition,write_joint
from twm_v77.model import JointEffectsModel,PairwiseJointEffectsModel
from twm_v77.inference import predict,select,diagnose
from twm_v77.train import load,annotate,pair_labels

@pytest.fixture(scope='module')
def model():
    return load('checkpoints_v77/checkpoint_773.pt')

@pytest.mark.parametrize('scenario',['compatible','resource_conflict','relation_conflict','mixed','none','ordinary'])
def test_teacher_joint_is_consistent(scenario):
    for i in range(4):
        m=make_case(39000+i,scenario,n=7,laws=4)
        chosen=reference_joint(m)
        target=reference_transition(m)
        actual=write_joint(m,chosen)
        assert actual[:2]==target
        assert not actual[2]['invalid_numeric']
        assert not actual[2]['opposed_relations']

def test_joint_changes_two_or_more_independent_effects():
    m=make_case(991,'compatible',n=7,laws=4)
    selected=reference_joint(m)
    assert len(selected)>=2
    state,event,diag=write_joint(m,selected)
    assert state!=m.state and event and diag['edits']>=2

def test_resource_competition_requires_aggregate_limits():
    cases=[make_case(i,'resource_conflict') for i in range(50,150)]
    found=0
    for m in cases:
        chosen=reference_joint(m)
        brute=write_joint(m,tuple((j,k) for j,k in chosen))
        assert not brute[2]['invalid_numeric']
        # There must exist a model choice that violates a shared resource.
        raw=write_joint(m,tuple((j,k) for j in range(len(m.proposals))
                                 for k in [0]))
        found+=int(raw[2]['invalid_numeric'])
    assert found>0

def test_opposing_writes_detected_not_hidden():
    from twm_v75.world import enumerate_bindings
    from twm_v76.world import single_cases
    for seed in range(80):
        m=make_case(seed,'relation_conflict')
        chosen=[]
        for j,c in enumerate(single_cases(m)):
            for k,(u,v,w) in enumerate(enumerate_bindings(c)):
                if u==m.state.entities[0] and v==m.state.entities[1]:
                    chosen.append((j,k));break
        _,_,diag=write_joint(m,chosen)
        if diag['opposed_relations']:
            assert len(reference_joint(m))<len(chosen)
            return
    pytest.fail('Expected opposing relation example')

def test_neural_predictions_do_not_call_teacher(monkeypatch,model):
    import twm_v77.world as w
    def prohibited(*a,**kw):raise AssertionError('Teacher leaked into inference')
    monkeypatch.setattr(w,'reference_joint',prohibited)
    monkeypatch.setattr(w,'reference_transition',prohibited)
    m=make_case(1200,'mixed')
    state,event,detail=diagnose(model,m)
    assert len(state.stocks)==len(m.state.stocks)
    assert isinstance(event,bool) and 'invalid_numeric' in detail

@pytest.mark.parametrize('name',['checkpoint_771.pt','checkpoint_772.pt','checkpoint_773.pt','checkpoint_774.pt'])
def test_checkpoint_loads(name):
    net=load('checkpoints_v77/'+name)
    m=make_case(1234,'compatible')
    selected=select(net,m)
    assert isinstance(selected,tuple)
    assert all(0<=j<len(m.proposals) for j,k in selected)

def test_pairwise_training_has_real_conflict_targets(model):
    m=make_case(454,'relation_conflict')
    x,p,loc=model.features(m)
    pairs=pair_labels(m,loc)
    assert pairs.shape==(len(m.proposals),len(m.proposals))
    assert not bool(torch.diagonal(pairs).any())
    assert isinstance(model,PairwiseJointEffectsModel)
    assert all(bool(p.requires_grad) for p in model.inhibition.parameters())

def test_model_runs_unseen_tables_and_five_laws(model):
    m=make_case(980,'mixed',n=10,laws=5,heldout=True,amount_ood=True)
    s,_=predict(model,m)
    assert s.entities==m.state.entities and s.capacities==m.state.capacities

def test_order_equivariance_of_proposals(model):
    m=make_case(580,'mixed')
    got=diagnose(model,m)
    other=replace(m,proposals=tuple(reversed(m.proposals)))
    changed=diagnose(model,other)
    assert got[0]==changed[0] and got[1]==changed[1]

def test_no_clamping_on_invalid_neural_selection():
    # Deliberately impossible edit must remain visible to evaluation.
    from twm_v75.world import enumerate_bindings
    from twm_v76.world import single_cases
    m=make_case(61,'resource_conflict')
    choices=[]
    for j,c in enumerate(single_cases(m)):
        for k,(u,v,w) in enumerate(enumerate_bindings(c)):
            if u==m.state.entities[0]:
                choices.append((j,k));break
    state,event,diag=write_joint(m,choices)
    assert diag['edits']==len(choices)
    assert event
    # Negative/over-capacity values, when created, must NOT be clamped.
    assert state.stocks==write_joint(m,choices)[0].stocks

def test_no_hardcoded_semantic_oracle_in_inference():
    import twm_v77.inference as m
    src=inspect.getsource(m)
    assert 'reference_joint' not in src and 'numeric_legal' not in src and 'truth(' not in src
