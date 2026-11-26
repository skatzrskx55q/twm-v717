"""v4.12: joint active discovery with NO complete source response catalog."""
import inspect,random
from pathlib import Path
from dataclasses import replace
import pytest
import torch
from twm.schema import Atom
from twm_v410.data import make_task,observe
from twm_v410.model import CONTEXTS,ProbeRequest,ProbeObservation
from twm_v49.model import load as load_graph
from twm_v412.model import (JointDiscoverySession,JointEvidenceNet,CrossObservation,
     CrossProbeRequest,evidence_features,load,_latent_log_evidence,_posterior_bit,FEATURE_DIM)
ROOT=Path(__file__).resolve().parents[1]

@pytest.fixture(scope='module')
def loaded():
    torch.set_num_threads(1)
    neural=load(ROOT/'checkpoints/twm_v412_joint.pt')
    _,graph=load_graph(ROOT/'checkpoints/twm_v49_relation.pt',
             ROOT/'checkpoints/twm_v46_graph.pt',hops=18)
    return neural,graph

def task_session(loaded,seed=41271,rel=2,arity=2,kind='matched'):
    t=make_task(random.Random(seed),rel,arity,kind)
    return t,JointDiscoverySession(loaded[0],t.demo,t.target,t.action)

def external(task,side,rel,ctx):
    if side=='source':
        return CrossObservation(side,observe(task.demo.before,task.demo.action.args[0],
             task.hidden_source_profiles,ProbeRequest(rel,ctx)))
    return CrossObservation(side,task.observe_target(ProbeRequest(rel,ctx)))

def full_evidence(t,s,rep=2):
    for rel in s.source_relations:
        for ctx in CONTEXTS:
            for _ in range(rep):s.update(external(t,'source',rel,ctx))
    for rel in s.relations:
        for ctx in CONTEXTS:
            if ctx!=t.heldout_context:
                for _ in range(rep):s.update(external(t,'target',rel,ctx))

def test_model_and_trained_weights(loaded):
    neural,_=loaded
    assert isinstance(neural,JointEvidenceNet)
    assert sum(p.numel() for p in neural.parameters())>6000
    assert len(evidence_features({0:[1,1],1:[0]},{0:[1]}))==FEATURE_DIM
    assert (ROOT/'checkpoints/twm_v412_joint.pt').stat().st_size>3000

def test_zero_complete_profiles_at_start(loaded):
    t,s=task_session(loaded)
    assert not any(s.measurements['source'][r] for r in s.source_relations)
    assert not any(s.measurements['target'][r] for r in s.relations)
    assert abs(s.posterior().novel_prob-.2)<1e-9
    assert s.decision(t.heldout_context).status=='abstained'

def test_planning_requests_external_world_not_truth(loaded):
    t,s=task_session(loaded)
    original=t.demo.before.facts,t.target.facts
    for _ in range(4):
        q=s.plan(CONTEXTS,tuple(c for c in CONTEXTS if c!=t.heldout_context),holdout_source=t.heldout_context)
        assert isinstance(q,CrossProbeRequest)
        assert q.side in ('source','target')
        if q.side=='target':assert q.context!=t.heldout_context
    assert original==(t.demo.before.facts,t.target.facts)
    assert len(s.probe_history)==0

def test_external_evidence_drives_posteriors(loaded):
    t,s=task_session(loaded,seed=41271)
    first=s.posterior()
    full_evidence(t,s,rep=2)
    last=s.posterior()
    assert last.main_probs[t.hidden_target_for_main]>.95
    assert last.main_probs[t.hidden_target_for_main]>first.main_probs[t.hidden_target_for_main]
    assert abs(sum(last.weights)-1.)<1e-8
    assert s.decision(t.heldout_context).status=='matched'
    result=s.predict(loaded[1],t.heldout_context)
    assert result.status=='predicted',result.diagnostic
    assert result.world.facts==t.expected.facts

@pytest.mark.parametrize('relations,arity',[(2,3),(3,4),(4,2)])
def test_full_partial_recovery_multiple_arities(loaded,relations,arity):
    t,s=task_session(loaded,seed=42100+relations+arity,rel=relations,arity=arity)
    full_evidence(t,s,rep=3)
    d=s.decision(t.heldout_context)
    assert d.status=='matched',(relations,arity,d)
    assert d.relation==t.hidden_target_for_main
    out=s.predict(loaded[1],t.heldout_context)
    assert out.status=='predicted' and out.world.facts==t.expected.facts

def test_source_heldout_unmeasured_requires_abstention(loaded):
    t,s=task_session(loaded)
    for relation in s.source_relations:
        for ctx in CONTEXTS:
            if relation!=s.source_main or ctx!=t.heldout_context:
                s.update(external(t,'source',relation,ctx))
    for relation in s.relations:
        for ctx in CONTEXTS:
            if ctx!=t.heldout_context:s.update(external(t,'target',relation,ctx))
    assert s.decision(t.heldout_context).diagnostic['reason']=='source_effect_unidentified'
    assert s.predict(loaded[1],t.heldout_context).world.facts==t.target.facts

def test_novel_world_abstains_with_sufficient_measured_contexts(loaded):
    t,s=task_session(loaded,seed=41071,rel=3,kind='novel')
    full_evidence(t,s,rep=3)
    d=s.decision(t.heldout_context)
    assert d.status=='abstained',d
    assert s.predict(loaded[1],t.heldout_context).world.facts==t.target.facts

def test_partial_joint_evidence_starts_consistent(loaded):
    t,s=task_session(loaded)
    query=s.plan(holdout_source=t.heldout_context)
    s.update(external(t,query.side,query.relation,query.context))
    p=s.posterior()
    assert min(p.weights)>=0 and abs(sum(p.weights)-1)<1e-10
    assert len(s.probe_history)==1

def test_repeated_noisy_source_and_target_allowed(loaded):
    t,s=task_session(loaded)
    r=s.source_main;c=CONTEXTS[0]
    first=external(t,'source',r,c);s.update(first)
    obs=first.measurement
    end=s.source_links[r]
    flip=Atom('probe_response',(end,))
    conflicting=ProbeObservation(obs.request,obs.before,
                 obs.after.with_facts(set(obs.after.facts)^{flip}))
    s.update(CrossObservation('source',conflicting))
    assert sorted(s.measurements['source'][r][0])==[0,1]
    assert abs(s.bit_probability('source',r,c)-.5)<1e-8


def test_repeated_same_measurement_object_rejected(loaded):
    t,s=task_session(loaded);x=external(t,'source',s.source_main,CONTEXTS[0])
    s.update(x)
    with pytest.raises(ValueError,match='already counted'):s.update(x)

def test_wrong_world_or_relation_rejected(loaded):
    t,s=task_session(loaded)
    q=external(t,'source',s.source_main,CONTEXTS[0])
    with pytest.raises(ValueError):s.update(CrossObservation('target',q.measurement))
    with pytest.raises(ValueError):s.update(CrossObservation('none',q.measurement))

def test_wrong_action_schema_rejected(loaded):
    t,_=task_session(loaded)
    from twm.schema import Action
    with pytest.raises(ValueError):JointDiscoverySession(loaded[0],t.demo,t.target,Action('other',t.action.args))

def test_latent_bit_does_not_change_on_repetition():
    eps=.06
    assert abs(_latent_log_evidence([],eps))<1e-12
    assert _posterior_bit([1]*8,eps)>.999
    assert _posterior_bit([0]*8,eps)<.001
    assert abs(_posterior_bit([1,0],eps)-.5)<1e-12

def test_heldout_only_novel_difference_is_unidentifiable(loaded):
    t,s=task_session(loaded,seed=41273)
    mapped=t.hidden_target_for_main
    idx=CONTEXTS.index(t.heldout_context)
    changed=list(t.hidden_target_profiles[mapped]);changed[idx]^=1
    other=replace(t,hidden_target_profiles={**t.hidden_target_profiles,mapped:tuple(changed)},
                   hidden_target_for_main=None,category='novel',expected=t.target)
    for r in t.hidden_target_profiles:
        for c in CONTEXTS:
            if c==t.heldout_context:continue
            p=ProbeRequest(r,c)
            assert t.observe_target(p).after==other.observe_target(p).after
    assert t.expected.facts!=other.expected.facts

def test_new_inference_never_loads_oracle():
    import twm_v412.model as m
    code=inspect.getsource(m)
    assert 'from twm_v410.data import' not in code
    assert 'hidden_source_profiles' not in code
    assert 'hidden_target_profiles' not in code
    assert 'expected.facts' not in code

def test_allowed_source_and_target_capabilities(loaded):
    t,s=task_session(loaded)
    q=s.plan(available_source=(CONTEXTS[1],),available_target=(),
             holdout_source=t.heldout_context)
    assert q.side=='source' and q.context==CONTEXTS[1]
    assert s.plan(available_source=(),available_target=()) is None

def test_validation_of_likelihood_assumptions(loaded):
    t,_=task_session(loaded)
    with pytest.raises(ValueError,match='error_rate'):JointDiscoverySession(loaded[0],t.demo,t.target,t.action,error_rate=.7)
    with pytest.raises(ValueError,match='novel_prior'):JointDiscoverySession(loaded[0],t.demo,t.target,t.action,novel_prior=1)
