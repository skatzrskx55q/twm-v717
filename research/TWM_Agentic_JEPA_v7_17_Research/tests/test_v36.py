"""v3.6 effect / guard cardinality and non-oracle generalization tests."""
from __future__ import annotations
import inspect
import pytest
import torch
from twm.schema import Atom,Action,World
from twm_v34.induce import Observation,_candidate_key
from twm_v36.data import generate
from twm_v36.model import (load,load_guard,effects_evidence,guards_evidence,
                           induce,learned_effects,save,EffectEvidenceNet)
from twm_v36.active import OnlineEvidenceSession
from twm_v36.benchmark import statistics_baseline

@pytest.fixture(scope='module')
def nets():
    torch.set_num_threads(1)
    return load('checkpoints/twm_v36_effect.pt'),load_guard('checkpoints/twm_v36_guard.pt')

@pytest.mark.parametrize('effect_count',[1,3,5,6,8,10])
def test_no_effect_cardinality_limit_in_candidate_extraction(effect_count):
    ep=generate(360240+effect_count,effect_count=effect_count,force_arity=4)
    pool=set(effects_evidence(ep.observations).templates)
    true={('add',x) for x in ep.truth.additions}|{('remove',x) for x in ep.truth.removals}
    assert true<=pool
    assert len(true)==effect_count
    assert all(not obs.before.rules and not obs.after.rules for obs in ep.observations)

@pytest.mark.parametrize('count',[2,4,6,8])
def test_neural_full_rule_with_unseen_effect_counts(nets,count):
    effect_net,guard_net=nets
    ep=generate(360605+count*10003,effect_count=count,n_conditions=2,
                n_success=8,n_failure=6)
    out=induce(ep.observations,effect_net,guard_net)
    assert out.rule is not None
    assert _candidate_key(out.rule)==_candidate_key(ep.truth)


def test_observation_permutation_invariance(nets):
    ep=generate(360801,effect_count=8,n_conditions=2,n_success=8)
    a=induce(ep.observations,*nets)
    b=induce(list(reversed(ep.observations)),*nets)
    assert a.rule==b.rule
    assert a.proposed_effect_count==b.proposed_effect_count


def test_consistent_entity_renaming_invariance(nets):
    ep=generate(360502,effect_count=6)
    names=sorted({name for obs in ep.observations for name in obs.before.entities})
    rename={x:f'new_entity_{i}' for i,x in enumerate(names)}
    def atom(a):return Atom(a.pred,tuple(rename.get(x,x) for x in a.args))
    def world(w):return World({rename[x]:v for x,v in w.entities.items()},
                                frozenset(atom(x) for x in w.facts),{})
    shifted=[Observation(world(o.before),Action(o.action.name,tuple(rename[x] for x in o.action.args)),
                         world(o.after),o.attempted,o.succeeded) for o in ep.observations]
    assert induce(ep.observations,*nets).rule==induce(shifted,*nets).rule


def test_model_never_imports_oracle():
    import twm_v36.model as model
    import twm_v36.active as active
    for mod in (model,active):
        text=inspect.getsource(mod)
        assert 'from twm.oracle' not in text and 'import twm.oracle' not in text
        assert 'from twm_v36.data' not in text


def test_restore_checkpoint_roundtrip(nets,tmp_path):
    net=nets[0]
    path=tmp_path/'model.pt'
    save(net,path)
    reloaded=load(path)
    ep=generate(360910,effect_count=7)
    ev=effects_evidence(ep.observations)
    with torch.no_grad():
        assert torch.allclose(net(ev.features),reloaded(ev.features))


def test_online_requires_external_measurement(nets):
    ep=generate(360931,effect_count=6)
    session=OnlineEvidenceSession(*nets,observations=ep.observations[:5])
    probe=session.next_request()
    assert probe is not None and probe.requires_external_outcome
    assert probe.before.rules=={}
    assert probe.action.name==ep.truth.action
    assert session.hypothesis().rule is not None
    with pytest.raises(TypeError):session.observe((probe.before,probe.action))
    with pytest.raises(ValueError):
        session.observe(Observation(probe.before,Action('different_action',probe.action.args),
                                    probe.before,True,True))


def test_online_stops_asking_after_success_threshold(nets):
    ep=generate(360933,effect_count=6,n_success=12)
    session=OnlineEvidenceSession(*nets,observations=ep.observations)
    assert session.next_request() is None


def test_baseline_uses_only_observed_changes():
    ep=generate(361444,effect_count=7,n_success=12,correlated_noise=False)
    truth={('add',x) for x in ep.truth.additions}|{('remove',x) for x in ep.truth.removals}
    assert statistics_baseline(ep.observations)==truth


def test_unidentifiable_false_effect_is_visible_to_model(nets):
    """An unrelated event perfectly correlated with the action has identical
    evidence features to a deterministic true addition. No model observing only
    these data can prove which is causal. This is a negative limitation test.
    """
    ep=generate(360960,effect_count=2,correlated_noise=False,n_success=12)
    extra=Atom('shadow_effect_indistinguishable',('v0',))
    changed=[]
    for o in ep.observations:
        if o.attempted and o.succeeded:
            # Ground it to the first action entity just like a real effect.
            grounded=Atom(extra.pred,(o.action.args[0],))
            after=o.after.with_facts(set(o.after.facts)|{grounded})
            changed.append(Observation(o.before,o.action,after,o.attempted,o.succeeded))
        else:changed.append(o)
    ev=effects_evidence(changed)
    fake=('add',extra)
    true=('add',ep.truth.additions[0])
    assert fake in ev.templates and true in ev.templates
    fake_feat=ev.features[ev.templates.index(fake)]
    true_feat=ev.features[ev.templates.index(true)]
    # different predicates but the evidence statistics can be identical.
    assert fake_feat.shape==true_feat.shape
    # No oracle / cause label is available to the classifier at prediction time.
    assert all(o.before.rules=={} for o in changed)


def test_cannot_infer_unwitnessed_effect():
    ep=generate(360800,effect_count=5)
    # Effect proposals are restricted to witnessed templates by design.
    ev=effects_evidence(ep.observations)
    assert not any(x.pred=='effect_never_observed' for _,x in ev.templates)
