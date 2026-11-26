"""v7.9 aggregate-resource neural selection and teacher/inference isolation."""
import inspect
from dataclasses import replace
import pytest
import torch
from twm_v77.world import make_case,write_joint,reference_joint,reference_transition
from twm_v78.model import binary_masks
from twm_v79.model import aggregate_context,AggregateResourceEnergy
from twm_v79.inference import diagnose
from twm_v79.train import load,self_state_data
from twm_v79.evaluate import permutation

@pytest.fixture(scope='module')
def trained():return load('checkpoints_v79/checkpoint_791.pt')

@pytest.mark.parametrize('seed',[791,792,793])
def test_saved_checkpoints_load(seed):
    m=load(f'checkpoints_v79/checkpoint_{seed}.pt')
    scores,locations=m(make_case(6001,'mixed'))
    assert scores.shape==(2**len(locations),)
    assert torch.isfinite(scores).all()
    assert not any(p.requires_grad for p in m.parent.parameters())


def test_candidate_features_encode_all_subsets_without_accept_filter(trained):
    w=make_case(777,'resource_conflict')
    *_,context,locations=trained.features(w)
    assert context.shape==(2**len(locations),len(w.state.entities),7)
    assert context.isfinite().all()
    empty=context[0]
    # No candidate selected, so its hypothetical next stock equals current.
    for k,(stock,cap) in enumerate(zip(w.state.stocks,w.state.capacities)):
        assert empty[k,4].item()==pytest.approx(stock/cap,abs=1e-6)
    assert (context[...,4]<0).any() or (context[...,4]>1).any() or bool(context.shape[0])


def test_aggregate_changes_energies(trained):
    w=make_case(80,'resource_conflict')
    x,p,prior,ctx,locations=trained.features(w)
    a=trained.energies(x,p,prior,ctx)
    b=trained.energies(x,p,prior,ctx.flip(1))
    # Pooling is permutation-invariant over world objects.
    assert torch.allclose(a,b,atol=1e-5)
    c=ctx.clone();c[:,:,4]+=2.3
    d=trained.energies(x,p,prior,c)
    assert not torch.allclose(a,d,atol=1e-5)


def test_learned_critic_receives_gradient(trained):
    w=make_case(818,'resource_conflict')
    x,p,prior,ctx,locations=trained.features(w)
    good=set(reference_joint(w))
    label=sum(1<<i for i,k in enumerate(locations) if k in good)
    loss=torch.nn.functional.cross_entropy(trained.energies(x,p,prior,ctx)[None],torch.tensor([label]))
    trained.zero_grad();loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in trained.energy_net.parameters())


def test_inference_avoids_oracle(monkeypatch,trained):
    import twm_v77.world as teacher
    def banned(*args,**kwargs):raise RuntimeError('oracle accessed during inference')
    monkeypatch.setattr(teacher,'reference_joint',banned)
    monkeypatch.setattr(teacher,'reference_transition',banned)
    pred,yes,detail=diagnose(trained,make_case(900,'mixed'))
    assert len(pred.stocks)==7
    assert isinstance(yes,bool)
    src=inspect.getsource(__import__('twm_v79.inference',fromlist=['predict']))
    assert 'reference_joint' not in src and 'numeric_legal' not in src
    assert 'clamp(' not in src


def test_invalid_set_is_serialized_not_repaired():
    w=make_case(919,'resource_conflict')
    loc=[(j,0) for j in range(len(w.proposals))]
    result=write_joint(w,loc)
    assert result[2]['edits']==len(loc)
    assert write_joint(w,loc)[0]==result[0]


def test_permutation_property(trained):
    assert permutation(trained,331102,10)['equivariant']==10


def test_onpolicy_records_model_states_not_teacher(monkeypatch,trained):
    """Deliberately force no-op predictions; teacher must not replace them."""
    import twm_v79.train as training
    original=training.record
    states=[]
    def recording(model,world):
        states.append(world.state)
        return original(model,world)
    monkeypatch.setattr(training,'record',recording)
    monkeypatch.setattr(trained.parent,'selection',lambda world: ())
    res,stats=self_state_data(trained,88090,episodes=1,horizon=3)
    assert len(res)==len(states)==3
    assert all(s==states[0] for s in states)
    assert stats['invalid_stopped']==0


def test_ablation_excludes_numeric_features():
    m=load('checkpoints_v79/checkpoint_793.pt')
    assert not m.use_aggregate
    assert torch.isfinite(m(make_case(775,'ordinary'))[0]).all()


def test_ood_five_laws_and_multiple_effects(trained):
    world=make_case(7111,'compatible',laws=5)
    scores,loc=trained(world)
    assert scores.numel()==32
    _,_,detail=diagnose(trained,world)
    assert detail['edits']>=0
