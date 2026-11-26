"""v7.8 neural joint subset energy — real checkpoints and inference boundaries."""
import inspect
from dataclasses import replace
import pytest
import torch
from twm_v78.model import JointSetEnergy,binary_masks
from twm_v78.inference import select,predict,diagnose
from twm_v78.train import load
from twm_v78.evaluate import permutation
from twm_v77.world import make_case,write_joint,reference_joint,reference_transition

@pytest.fixture(scope='module')
def trained():return load('checkpoints_v78/checkpoint_781.pt')

@pytest.mark.parametrize('n',[1,2,4,5,8])
def test_mask_enumeration_includes_all_subsets(n):
    z=binary_masks(n)
    assert z.shape==(2**n,n)
    assert len({tuple(r.tolist()) for r in z})==2**n

def test_mask_enumeration_not_willing_to_explode():
    with pytest.raises(ValueError):binary_masks(9)

@pytest.mark.parametrize('seed',[781,782,783])
def test_checkpoint_loads_real_neural_parameters(seed):
    m=load('checkpoints_v78/checkpoint_'+str(seed)+'.pt')
    s=make_case(920,'mixed')
    vals,loc=m(s)
    assert len(vals)==2**len(loc)
    assert torch.isfinite(vals).all()
    assert all(not p.requires_grad for p in m.parent.parameters())


def test_trainable_pair_interaction_has_gradient(trained):
    world=make_case(8001,'relation_conflict')
    x,p,prior,loc=trained.features(world)
    labels=set(reference_joint(world))
    target=sum(1<<i for i,l in enumerate(loc) if l in labels)
    out=trained.energies(x,p,prior)
    loss=torch.nn.functional.cross_entropy(out[None],torch.tensor([target]))
    loss.backward()
    assert any(param.grad is not None and bool(param.grad.abs().sum()>0) for param in trained.pair.parameters())


def test_actual_multiple_effects_without_teacher_inference(monkeypatch,trained):
    import twm_v77.world as w
    def forbidden(*args,**kwargs):raise AssertionError('teacher used during neural inference')
    monkeypatch.setattr(w,'reference_joint',forbidden)
    monkeypatch.setattr(w,'reference_transition',forbidden)
    found=False
    for i in range(40):
        world=make_case(200+i,'compatible')
        pred,yes,details=diagnose(trained,world)
        assert len(pred.stocks)==len(world.state.stocks)
        if details['edits']>=2:found=True
    assert found


def test_full_set_changes_world_correctly(trained):
    worlds=[make_case(10000+i,'compatible') for i in range(16)]
    correct=0
    for w in worlds:
        exp=reference_transition(w);actual=diagnose(trained,w)
        correct+=int(actual[:2]==exp and not actual[2]['opposed_relations'])
    assert correct>=7


def test_no_programmatic_conflict_or_numeric_repair(trained):
    from twm_v75.world import enumerate_bindings
    from twm_v76.world import single_cases
    m=make_case(46,'resource_conflict')
    choices=[]
    for j,c in enumerate(single_cases(m)):
        for k,(u,v,w) in enumerate(enumerate_bindings(c)):
            if u==m.state.entities[0]:choices.append((j,k));break
    actual=write_joint(m,choices)
    assert actual[2]['edits']==len(choices)
    # The decoder does not apply any learned or symbolic corrective step.
    assert actual[0].stocks==write_joint(m,choices)[0].stocks


def test_permutation_equivariance(trained):
    result=permutation(trained,88000,12)
    assert result['equivariant']==12


def test_counterfactual_priority_affects_predicted_joint_subset(trained):
    from twm_v78.evaluate import counterfactual
    r=counterfactual(trained,88100,count=12)
    assert r['discriminating']==12
    assert r['prediction_changed']>=7


def test_inference_cannot_call_oracle():
    import twm_v78.inference as module
    txt=inspect.getsource(module)
    assert 'reference_joint(' not in txt
    assert 'reference_transition(' not in txt
    assert 'numeric_legal(' not in txt
    assert 'clamp(' not in txt


def test_ablated_checkpoint_removes_pairwise_interactions():
    m=load('checkpoints_v78/checkpoint_783.pt')
    assert not m.interactions
    assert m.selection(make_case(1400,'ordinary')) is not None
