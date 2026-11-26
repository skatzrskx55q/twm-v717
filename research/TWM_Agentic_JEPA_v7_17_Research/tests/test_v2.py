import random,inspect
import torch
from twm.schema import World,Atom,Action
from twm.oracle import step as oracle_step
from twm.data import canonical_demo
from twm_v2.data import paired_worlds
from twm_v2.model import TWM_JEPA_V2,loss_components,paired_features
from twm_v2.evaluate import one_step,fingerprint,SEEDS


def test_counterfactual_pairs_no_confounds():
    for split in ('train','swap','new'):
        for seed in (1,2,3,4,5):
            pos,neg,action,tp,tn=paired_worlds(random.Random(seed),split)
            assert pos.entities==neg.entities and pos.facts==neg.facts
            assert pos.rules != neg.rules
            assert oracle_step(pos,action)[1] is True
            assert oracle_step(neg,action)[1] is False
            assert tp.facts!=tn.facts


def test_neural_gradients():
    torch.manual_seed(10)
    model=TWM_JEPA_V2(dim=32,layers=1)
    world,other,action,target,neg_target=paired_worlds(random.Random(9))
    out=model(world,action,target)
    loss,_=loss_components(out,world,target,True)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.transition.matcher.net[0].weight.grad is not None
    assert model.transition.valid_head.weight.grad is not None
    assert model.transition.edit_head[0].weight.grad is not None
    model.update_ema()
    pred,valid,prob=model.predict(world,action)
    assert 0 <= prob <= 1 and isinstance(pred,World)


def test_identity_feature_is_agnostic_to_ids():
    a=Atom('matches',('a','b'))
    b=Atom('matches',('a','b'))
    c=Atom('matches',('a','c'))
    w={'a':'actor','b':'key','c':'key'}
    ren={'a':'new_0','b':'new_1','c':'new_2'}
    remapped={ren[k]:v for k,v in w.items()}
    rename=lambda x: Atom(x.pred,tuple(ren[k] for k in x.args))
    assert paired_features(a,b,w)==paired_features(rename(a),rename(b),remapped)
    assert paired_features(a,c,w)==paired_features(rename(a),rename(c),remapped)
    assert paired_features(a,b,w)!=paired_features(a,c,w)


def test_v2_output_equivariant_to_rename():
    model=TWM_JEPA_V2(dim=32,layers=1).eval()
    pos,neg,action,tpos,tneg=paired_worlds(random.Random(19))
    rename={k:'e'+str(i) for i,k in enumerate(reversed(list(pos.entities)))}
    world=World({rename[k]:v for k,v in reversed(list(pos.entities.items()))},
                frozenset(Atom(a.pred,tuple(rename[x] for x in a.args)) for a in pos.facts),pos.rules)
    act=Action(action.name,tuple(rename[x] for x in action.args))
    with torch.no_grad():
        a=model.transition(pos,action);b=model.transition(world,act)
    assert torch.allclose(a['validity'],b['validity'],atol=1e-5)
    edits_a={x:y for x,y in zip(a['candidates'],a['edits'])}
    edits_b={Atom(x.pred,tuple({v:k for k,v in rename.items()}[z] for z in x.args)):y
             for x,y in zip(b['candidates'],b['edits'])}
    assert edits_a.keys()==edits_b.keys()
    assert all(torch.allclose(edits_a[k],edits_b[k],atol=1e-5) for k in edits_a)


def test_no_oracle_imports_in_v2_inference():
    import twm_v2.model as module
    source=inspect.getsource(module)
    assert 'from twm.oracle' not in source
    assert 'import twm.oracle' not in source
    assert 'oracle_step(' not in source


def test_disjoint_split_seeds():
    assert len(set(SEEDS.values()))==3
    samples=[]
    from twm_v2.data import sample_example
    for split in ('train','swap','new'):
        rng=random.Random(SEEDS[split])
        samples.append(set(fingerprint(w,a) for w,a,t,ok in
                           [sample_example(rng,split) for _ in range(20)]))
    assert not(samples[0]&samples[1] or samples[0]&samples[2] or samples[1]&samples[2])
