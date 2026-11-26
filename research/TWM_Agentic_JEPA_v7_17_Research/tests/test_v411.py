"""TWM v4.11: measured replicates, falsification, calibrated uncertainty."""
import inspect,random
from pathlib import Path
import pytest
import torch
from twm.schema import Atom
from twm_v410.model import CONTEXTS,ProbeRequest,ProbeObservation,relation_endpoints
from twm_v410.data import make_task
from twm_v49.model import load as graph_load
from twm_v411.model import (RepeatEvidenceNet,RepairSession,repeat_features,load,
                            FEATURE_DIM)
ROOT=Path(__file__).resolve().parents[1]

@pytest.fixture(scope='module')
def loaded():
    torch.set_num_threads(1)
    model=load(ROOT/'checkpoints/twm_v411_reliability.pt')
    _,graph=graph_load(ROOT/'checkpoints/twm_v49_relation.pt',
                       ROOT/'checkpoints/twm_v46_graph.pt',hops=18)
    return model,graph

def session_for(loaded,seed=41173,relations=3,arity=2,category='matched'):
    task=make_task(random.Random(seed),relations,arity,category)
    return task,RepairSession(loaded[0],task.demo,task.source_observations,task.target,task.action)

def allowed(task):return tuple(ctx for ctx in CONTEXTS if ctx!=task.heldout_context)

def observe_n(task,session,n,noise=0.,seed=1):
    rng=random.Random(seed)
    for _ in range(n):
        req=session.plan(allowed(task))
        assert req is not None and req.context!=task.heldout_context
        session.update(task.observe_target(req,noise=noise,rng=rng))


def test_v411_checkpoint_training(loaded):
    m,_=loaded
    assert isinstance(m,RepeatEvidenceNet)
    assert sum(p.numel() for p in m.parameters())>3000
    assert (ROOT/'checkpoints/twm_v411_reliability.pt').stat().st_size>3000
    assert len(repeat_features((0,1,1,0,0,1,1,0),{0:[1,0,1]}))==FEATURE_DIM


def test_independent_replicates_can_disagree(loaded):
    task,session=session_for(loaded,seed=41174)
    req=session.plan(allowed(task))
    obs=task.observe_target(req)
    session.update(obs)
    link=relation_endpoints(task.target,task.action.args[0])[req.relation]
    flip=Atom('probe_response',(link,))
    reverse=ProbeObservation(req,obs.before,obs.after.with_facts(set(obs.after.facts)^{flip}))
    session.update(reverse)
    values=session.measurements[req.relation][CONTEXTS.index(req.context)]
    assert sorted(values)==[0,1]
    assert len(session.probe_history)==2


def test_same_measurement_object_cannot_be_recounted(loaded):
    task,session=session_for(loaded)
    obs=task.observe_target(session.plan(allowed(task)))
    session.update(obs)
    with pytest.raises(ValueError,match='same measurement object'):session.update(obs)


def test_invalid_outcome_rejected(loaded):
    task,session=session_for(loaded)
    obs=task.observe_target(session.plan(allowed(task)))
    invalid=ProbeObservation(obs.request,obs.before,
        obs.after.with_facts(set(obs.after.facts)|{Atom('lit',(task.action.args[0],))}))
    with pytest.raises(ValueError,match='unexpected'):session.update(invalid)


def test_no_target_truth_module_in_inference():
    import twm_v411.model as inference
    source=inspect.getsource(inference)
    assert 'from twm_v410.data import' not in source
    assert 'hidden_target_profiles' not in source
    assert 'expected.facts' not in source


def test_planning_does_not_execute_world(loaded):
    task,session=session_for(loaded)
    old=task.target.facts
    for _ in range(3):
        req=session.plan(allowed(task))
        assert isinstance(req,ProbeRequest)
        assert len(session.probe_history)==0
    assert task.target.facts==old


def test_no_measurements_abstains(loaded):
    task,session=session_for(loaded)
    d=session.decision()
    assert d.status=='abstained'
    result=session.predict(loaded[1],task.heldout_context)
    assert result.world.facts==task.target.facts


@pytest.mark.parametrize('arity,relations',[(2,2),(2,3),(3,3),(4,3),(2,4)])
def test_full_observations_recover_matching_link(loaded,arity,relations):
    task,session=session_for(loaded,seed=41173+arity*10+relations,relations=relations,arity=arity)
    for rel in sorted(session.target_links):
        for ctx in allowed(task):
            for _ in range(2):
                session.update(task.observe_target(ProbeRequest(rel,ctx)))
    dec=session.decision()
    assert dec.status=='matched',dec.diagnostic
    assert dec.relation==task.hidden_target_for_main
    result=session.predict(loaded[1],task.heldout_context)
    assert result.status=='predicted',result.diagnostic
    assert result.world.facts==task.expected.facts


def test_novel_law_rejected_with_complete_available_data(loaded):
    task,session=session_for(loaded,seed=41071,relations=3,category='novel')
    for rel in sorted(session.target_links):
        for ctx in allowed(task):
            for _ in range(2):session.update(task.observe_target(ProbeRequest(rel,ctx)))
    assert session.decision().status=='abstained'
    assert session.predict(loaded[1],task.heldout_context).world.facts==task.target.facts


def test_falsification_requires_distinct_contexts(loaded):
    task,session=session_for(loaded)
    req=ProbeRequest(sorted(session.target_links)[0],allowed(task)[0])
    for _ in range(20):session.update(task.observe_target(req))
    assert session.decision().status=='abstained'


def test_posterior_normalizes_and_novel_has_positive_prior(loaded):
    task,session=session_for(loaded)
    p=session.posterior()
    assert abs(float(sum(p.weights))-1.)<1e-9
    assert abs(p.novel_prob-.2)<1e-9
    assert abs(sum(p.main_probs.values())+p.novel_prob-1.)<1e-8


def test_wrong_context_never_applied_to_world(loaded):
    task,session=session_for(loaded)
    observe_n(task,session,20)
    wrong=next(ctx for ctx in CONTEXTS if ctx!=task.heldout_context)
    result=session.predict(loaded[1],wrong)
    assert result.status=='abstained'
    assert result.world.facts==task.target.facts


def test_falsification_probe_measurable(loaded):
    task,session=session_for(loaded,seed=41172,relations=4)
    observe_n(task,session,12,noise=.05,seed=3001)
    assert any(session.measurements.values())
    assert all(c!=task.heldout_context for r,c,_ in session.probe_history)
    decision=session.decision()
    assert decision.status in ('matched','abstained')


def test_unknown_law_is_latent_stable_bit_not_fresh_coin(loaded):
    """Regression: repetition must not unfairly punish a coherent novel law.

    A misspecified independent-coin unknown model fails this test: repeated
    identical readings crush its probability despite fixed underlying law.
    """
    task,session=session_for(loaded,seed=41071,relations=3,category='novel')
    for relation in session.relations:
        for ctx in allowed(task):
            for _ in range(2):
                session.update(task.observe_target(ProbeRequest(relation,ctx)))
    first=session.posterior().novel_prob
    assert first>.9
    for _ in range(20):
        session.update(task.observe_target(ProbeRequest(session.relations[0],allowed(task)[0])))
    after=session.posterior().novel_prob
    assert after>.9
    assert session.decision().status=='abstained'


def test_novel_difference_only_in_unprobeable_context_is_unidentifiable(loaded):
    """Two worlds give exactly the same permitted measurements.

    Any agent claiming guaranteed detection of every novel law from those
    measurements would violate basic observational identifiability.
    """
    from dataclasses import replace
    task,_=session_for(loaded,seed=41191)
    key=task.hidden_target_for_main
    idx=CONTEXTS.index(task.heldout_context)
    altered=list(task.hidden_target_profiles[key]);altered[idx]=1-altered[idx]
    profiles=dict(task.hidden_target_profiles);profiles[key]=tuple(altered)
    unknown=replace(task,hidden_target_profiles=profiles,category='novel',
                    hidden_target_for_main=None,expected=task.target)
    for rel in task.hidden_target_profiles:
        for ctx in allowed(task):
            req=ProbeRequest(rel,ctx)
            orig=task.observe_target(req)
            new=unknown.observe_target(req)
            assert orig.before==new.before and orig.after==new.after
    assert task.expected.facts!=unknown.expected.facts
