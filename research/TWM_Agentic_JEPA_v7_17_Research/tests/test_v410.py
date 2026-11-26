"""TWM v4.10: behavioral relation identity, external experiments, conservative transfer."""
import inspect,random
from pathlib import Path
import pytest
import torch
from twm.schema import Atom,World
from twm_v49.model import load as load_graph
from twm_v49.model import infer_correspondence,transition_predict as structural_predict
from twm_v410.model import (load,BehavioralSession,ProbeRequest,ProbeObservation,
    CONTEXTS,read_probe,relation_endpoints,pair_features)
from twm_v410.data import make_task
from twm_v410.benchmark import symbolic_decision,predict_given_relation

ROOT=Path(__file__).resolve().parents[1]

@pytest.fixture(scope='module')
def weights():
    torch.set_num_threads(1)
    b=load(ROOT/'checkpoints/twm_v410_behavior.pt')
    a,g=load_graph(ROOT/'checkpoints/twm_v49_relation.pt',ROOT/'checkpoints/twm_v46_graph.pt',hops=18)
    return b,a,g

def setup(seed,weights,relations=3,arity=2,category='matched',budget=10):
    b,a,g=weights
    t=make_task(random.Random(seed),relations=relations,arity=arity,category=category)
    session=BehavioralSession(b,t.demo,t.source_observations,t.target,t.action)
    available=[ctx for ctx in CONTEXTS if ctx!=t.heldout_context]
    for i in range(budget):
        request=session.plan(available)
        if request is None:break
        assert request.context!=t.heldout_context
        session.update(t.observe_target(request))
    return t,session,g

def test_checkpoint_trained(weights):
    b,a,g=weights
    assert (ROOT/'checkpoints/twm_v410_behavior.pt').stat().st_size>3000
    assert sum(p.numel() for p in b.parameters())>1000
    assert g.hops==18

def test_structural_signatures_really_indistinguishable(weights):
    from twm_v49.model import signatures
    t=make_task(random.Random(48811),3,arity=2)
    src=signatures(t.demo.before,t.demo.action)
    tgt=signatures(t.target,t.action)
    assert len(src)==len(tgt)==3
    assert len({tuple(x.tolist()) for x in src.values()})==1
    assert len({tuple(x.tolist()) for x in tgt.values()})==1
    assert {a.pred for a in t.demo.before.facts}.isdisjoint({a.pred for a in t.target.facts if len(a.args)>1})

def test_source_law_comes_from_actual_before_after(weights):
    t=make_task(random.Random(41071),2)
    b,_,_=weights
    s=BehavioralSession(b,t.demo,t.source_observations,t.target,t.action)
    assert len(s.source_profiles)==2
    assert all(len(profile)==8 for profile in s.source_profiles.values())
    for obs in t.source_observations:
        i,bit=read_probe(obs,t.demo.action.args[0])
        assert bit==s.source_profiles[obs.request.relation][i]

def test_probe_returns_a_real_measured_state_transition():
    t=make_task(random.Random(38208),2)
    rel=next(iter(relation_endpoints(t.target,t.action.args[0])))
    p=ProbeRequest(rel,(1,0,1))
    obs=t.observe_target(p)
    index,bit=read_probe(obs,t.action.args[0])
    assert index==5
    assert bit==len(obs.after.facts-obs.before.facts)
    assert obs.before is not t.target

@pytest.mark.parametrize('relations,arity',[(2,2),(3,2),(3,3),(3,4),(4,2)])
def test_neural_verified_transfer(weights,relations,arity):
    # Use enough probes to verify target identities; never probe heldout context.
    t,s,g=setup(41071,weights,relations,arity,budget=18)
    p=s.predict(g,t.heldout_context)
    assert p.status=='predicted',p.diagnostic
    assert p.world.facts==t.expected.facts
    assert symbolic_decision(s)==t.hidden_target_for_main


def test_structural_frozen_version_cannot_assume_semantic_identity(weights):
    t,s,g=setup(41071,weights,3,2)
    _,old,_=weights
    frozen=structural_predict(old,g,t.demo,t.target,t.action)
    assert frozen.status in ('abstained','unchanged')
    assert s.predict(g,t.heldout_context).status=='predicted'

def test_no_evidence_no_transfer(weights):
    t=make_task(random.Random(41071),3)
    b,_,g=weights
    s=BehavioralSession(b,t.demo,t.source_observations,t.target,t.action)
    p=s.predict(g,t.heldout_context)
    assert p.status=='abstained' and p.world.facts==t.target.facts

def test_insufficient_data_cannot_determine_semantic_mapping(weights):
    t=make_task(random.Random(41071),3)
    b,_,g=weights
    s=BehavioralSession(b,t.demo,t.source_observations,t.target,t.action)
    req=s.plan([ctx for ctx in CONTEXTS if ctx!=t.heldout_context])
    s.update(t.observe_target(req))
    assert s.decision().status=='abstained'

def test_rejects_unrelated_probe_world(weights):
    t=make_task(random.Random(93018),3)
    b,_,_=weights
    s=BehavioralSession(b,t.demo,t.source_observations,t.target,t.action)
    req=s.plan()
    obs=t.observe_target(req)
    wrong=ProbeObservation(req,obs.before.with_facts(set(obs.before.facts)|{Atom('surprise',(t.action.args[0],))}),obs.after)
    with pytest.raises(ValueError,match='differs'):s.update(wrong)

def test_rejects_fabricated_effect_edits(weights):
    t=make_task(random.Random(93028),2)
    b,_,_=weights
    s=BehavioralSession(b,t.demo,t.source_observations,t.target,t.action)
    req=s.plan();obs=t.observe_target(req)
    fake=ProbeObservation(req,obs.before,obs.after.with_facts(set(obs.after.facts)|{Atom('lit',(t.action.args[0],))}))
    with pytest.raises(ValueError,match='unexpected'):s.update(fake)

def test_target_query_flags_are_checked(weights):
    t=make_task(random.Random(93039),3)
    b,_,_=weights
    s=BehavioralSession(b,t.demo,t.source_observations,t.target,t.action)
    request=s.plan();obs=t.observe_target(request)
    fake=ProbeObservation(ProbeRequest(request.relation,(0,0,0)),obs.before,obs.after)
    if request.context!=(0,0,0):
        with pytest.raises(ValueError):s.update(fake)

def test_wrong_context_does_not_mutate_world(weights):
    t,s,g=setup(41071,weights,3,2)
    wrong=next(x for x in CONTEXTS if x!=t.heldout_context)
    p=s.predict(g,wrong)
    assert p.status=='abstained' and p.world.facts==t.target.facts
    assert p.diagnostic['reason']=='context_state_mismatch'

def test_external_measurement_is_separate_from_planning(weights):
    import twm_v410.model as inference
    code=inspect.getsource(inference)
    assert 'from .data import' not in code
    assert 'hidden_target_for_main' not in code
    t=make_task(random.Random(93039),3)
    b,_,_=weights
    s=BehavioralSession(b,t.demo,t.source_observations,t.target,t.action)
    request=s.plan()
    assert isinstance(request,ProbeRequest)
    assert not s.target_evidence
    assert s.target.facts==t.target.facts

def test_learned_scores_distinguish_measured_match_from_mismatch(weights):
    b,_,_=weights
    positive=pair_features((1,0,1,1,0,1,0,0),{0:1,1:0,2:1,3:1,4:0,5:1,6:0,7:0})
    negative=pair_features((1,0,1,1,0,1,0,0),{0:0,1:1,2:0,3:0,4:1,5:0,6:1,7:1})
    assert b(positive[None]).sigmoid().item()>b(negative[None]).sigmoid().item()

def test_observation_conflicts_never_silently_rewritten(weights):
    t=make_task(random.Random(41071),2)
    b,_,_=weights
    s=BehavioralSession(b,t.demo,t.source_observations,t.target,t.action)
    req=s.plan();obs=t.observe_target(req)
    s.update(obs)
    endpoint=relation_endpoints(t.target,t.action.args[0])[req.relation]
    resp=Atom('probe_response',(endpoint,))
    opposite=obs.after.with_facts(set(obs.after.facts)^{resp})
    with pytest.raises(ValueError,match='conflicting'):s.update(ProbeObservation(req,obs.before,opposite))

def test_novel_semantics_can_force_safe_abstention(weights):
    t,s,g=setup(41071,weights,3,2,category='novel',budget=18)
    p=s.predict(g,t.heldout_context)
    assert p.status=='abstained' and p.world.facts==t.target.facts

def test_identical_structures_opposite_causal_semantics(weights):
    """A genuine paired counterfactual: *identical before graphs* require
    different outcomes after controlled tests of relation behavior."""
    from dataclasses import replace
    from twm_v410.model import relation_endpoints
    b,_,graph=weights
    one=make_task(random.Random(41071),relations=2)
    names=list(one.hidden_target_profiles)
    inverted={names[0]:one.hidden_target_profiles[names[1]],
              names[1]:one.hidden_target_profiles[names[0]]}
    second_main=next(k for k,v in inverted.items()
                     if v==one.hidden_source_profiles[next(k for k in one.hidden_source_profiles if
                        relation_endpoints(one.demo.before,one.demo.action.args[0])[k]==
                        next(a.args[0] for a in one.demo.after.facts-one.demo.before.facts if a.pred=='lit'))])
    end=relation_endpoints(one.target,one.action.args[0])[second_main]
    two=replace(one,hidden_target_profiles=inverted,hidden_target_for_main=second_main,
                expected=one.target.with_facts(set(one.target.facts)|{Atom('lit',(end,))}))
    assert one.demo==two.demo and one.target==two.target
    assert one.hidden_target_for_main!=two.hidden_target_for_main
    predictions=[]
    for world in (one,two):
        session=BehavioralSession(b,world.demo,world.source_observations,world.target,world.action)
        allowed=[c for c in CONTEXTS if c!=world.heldout_context]
        for _ in range(12):
            req=session.plan(allowed)
            assert req is not None
            session.update(world.observe_target(req))
        result=session.predict(graph,world.heldout_context)
        assert result.status=='predicted'
        assert result.world.facts==world.expected.facts
        predictions.append(result.world.facts)
    assert predictions[0]!=predictions[1]

def test_measured_source_gate_off_does_not_mutate_target(weights):
    b,_,graph=weights
    t,s,_=setup(41071,weights,3,2,budget=16)
    inactive=next(ctx for idx,ctx in enumerate(CONTEXTS)
                  if s.source_profiles[s.source_main][idx]==0)
    before=set(t.target.facts)
    before={x for x in before if not x.pred.startswith('ctx_')}
    before|={Atom(f'ctx_{i}',(t.action.args[0],)) for i,bit in enumerate(inactive) if bit}
    s.target=t.target.with_facts(before)
    prediction=s.predict(graph,inactive)
    assert prediction.status=='unchanged'
    assert prediction.world.facts==s.target.facts


def test_novel_truth_table_with_all_permitted_probes_is_rejected(weights):
    t,s,g=setup(41071,weights,3,2,category='novel',budget=21)
    assert all(len(s.target_evidence[r])==7 for r in s.target_links)
    result=s.predict(g,t.heldout_context)
    assert result.status=='abstained'
    assert result.world.facts==t.target.facts
