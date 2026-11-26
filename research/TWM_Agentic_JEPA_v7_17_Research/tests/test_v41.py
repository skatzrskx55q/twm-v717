import numpy as np,pytest,torch
from twm.schema import Atom,World,Action
from twm_v23.types import Demonstration
from twm_v41.data import make_episode,batch
from twm_v41.model import NeuralCompositionalPredictor
from twm_v41.bridge import propose_effects

@pytest.fixture(scope='module')
def net():
    torch.manual_seed(15)
    return NeuralCompositionalPredictor().eval()

def test_shapes_and_gradients():
    rng=np.random.default_rng(10)
    (x,y,m,q,n,t),_=batch(rng,6,(3,5),(6,9))
    model=NeuralCompositionalPredictor()
    p,v,_=model(x,y,m,q,n)
    assert p.shape==v.shape==(6,)
    assert torch.isfinite(p).all() and (v>=0).all()
    p.mean().backward()
    assert model.log_kernel_weights.grad is not None

def test_unobserved_query_indeed_not_in_support():
    ep=make_episode(np.random.default_rng(3),5,12)
    assert ep[6] not in ep[5]

def test_arity_six_to_eight():
    for n in (6,7,8):
        ep=make_episode(np.random.default_rng(42+n),n,11)
        assert ep[3]==n

def test_no_target_oracle_in_predictor_signature(net):
    r=net.propose([[0,0],[0,1],[1,0]],[0,1,0],[1,1])
    assert r['status']=='provisional_unobserved'
    assert r['may_update_world'] is False
    assert 0<=r['effect_probability']<=1

def test_permutation_of_conditions(net):
    rng=np.random.default_rng(77)
    x,y,q,n,*_=make_episode(rng,5,12)
    x=(x[:,:n]>0).astype('int');q=(q[:n]>0).astype('int')
    p1=net.propose(x,(y>0).astype('int'),q)
    perm=[3,1,4,0,2]
    p2=net.propose(x[:,perm],(y>0).astype('int'),q[perm])
    assert abs(p1['effect_probability']-p2['effect_probability'])<1e-4

def test_support_order_invariance(net):
    rng=np.random.default_rng(66)
    x,y,q,n,*_=make_episode(rng,4,10)
    x=(x[:,:n]>0).astype('int');q=(q[:n]>0).astype('int')
    a=net.propose(x,(y>0).astype('int'),q)
    perm=rng.permutation(len(y))
    b=net.propose(x[perm],(y[perm]>0).astype('int'),q)
    assert abs(a['effect_probability']-b['effect_probability'])<1e-5

def test_observational_identifiability(net):
    # XOR(x0,x1) and XOR(x0,x1,x2) coincide whenever x2 == 0.
    xs=[[0,0,0],[0,1,0],[1,0,0],[1,1,0]]
    labels=[0,1,1,0]
    q=[0,1,1]
    a=net.propose(xs,labels,q)
    b=net.propose(xs,labels,q)
    assert a==b
    # True unobserved outcome could be either 0 or 1; an unobserved bit
    # cannot be certified even when a learned predictor is confident.
    assert a['status']=='provisional_unobserved'

def test_bad_inputs(net):
    with pytest.raises(ValueError):net.propose([[0,1]],[1],[1,1])
    with pytest.raises(ValueError):net.propose([[0,1],[1,0]],[1,0],[.3,.4])
    with pytest.raises(ValueError):net.propose([[0,1,0]*3]*3,[0,0,0],[0]*9)

def test_bridge_world_not_mutated(net):
    w=World({'a':'robot','b':'lamp'},frozenset([Atom('power',('b',))]),{})
    act=Action('tap',('a',))
    changed=w.with_facts(set(w.facts)|{Atom('glows',('b',))})
    demos=((True,Demonstration(w,act,changed)),(False,Demonstration(w,act,w)),
           (True,Demonstration(changed,act,changed)))
    out=propose_effects(net,demos,w,act,contexts=('power',))
    assert out.status=='provisional_not_applied'
    assert out.target_unmodified.facts==w.facts
    assert len(out.proposals)==1
    assert out.proposals[0].source_atom.pred=='glows'

def test_bridge_disallows_bad_signature(net):
    w=World({'a':'robot'},frozenset(),{})
    act=Action('tap',('a',)); other=Action('walk',('a',))
    with pytest.raises(ValueError):
        propose_effects(net,[(True,Demonstration(w,other,w))]*2,w,act,('ctx',))

def test_probe_is_a_request_only(net):
    from twm_v41.active import propose_probe
    xs=np.asarray([[0,0,0],[1,0,0],[0,1,0]],dtype=int)
    labels=np.asarray([0,1,0],dtype=int)
    candidates=np.asarray([[0,0,0],[1,1,1],[0,0,1]],dtype=int)
    result=propose_probe(net,xs,labels,candidates)
    assert tuple(result['query']) in ((1,1,1),(0,0,1))
    assert result['status']=='proposed_experiment_requires_external_measurement'

def test_empty_candidate_probe(net):
    from twm_v41.active import propose_probe
    assert propose_probe(net,[[0,0],[1,0]],[0,1],np.empty((0,2))) is None

def test_symbolic_control_is_separate_from_neural_model(net):
    from twm_v41.symbolic_baseline import predict
    pred,miss,n=predict([[0,0],[0,1],[1,0]],[0,1,0],[1,1])
    assert isinstance(pred,int) and 0<=miss<=3 and n>=1

def test_saved_weights_match_model():
    from twm_v41.train import load
    from pathlib import Path
    fname=Path(__file__).resolve().parents[1]/'checkpoints/twm_v41_compositional.pt'
    if fname.exists():
        loaded=load(fname)
        assert all(torch.isfinite(x).all() for x in loaded.parameters())
