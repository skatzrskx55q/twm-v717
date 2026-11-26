"""TWM v4.13: test competing programs and information limits, not only wins."""
from dataclasses import replace
import inspect,random
from pathlib import Path
import pytest,torch
from twm_v410.model import CONTEXTS,ProbeRequest
from twm_v410.data import observe
from twm_v412.model import CrossObservation
from twm_v412.benchmark import external_measurement
from twm_v49.model import load as graph_load
from twm_v413.data import make_program_task,LAW_TRUTHS
from twm_v413.model import (ProgramDiscoverySession,ProgramEvidence,
    observation_features,ProgramRecognitionNet,LAWS,N_LAWS,FEATURE_DIM,load)

ROOT=Path(__file__).resolve().parents[1]

@pytest.fixture(scope='module')
def models():
    torch.set_num_threads(1)
    neural=load(ROOT/'checkpoints/twm_v413_program.pt')
    _,graph=graph_load(ROOT/'checkpoints/twm_v49_relation.pt',
                        ROOT/'checkpoints/twm_v46_graph.pt',hops=18)
    return neural,graph

def new(seed=1301,relations=2,arity=2,kind='structured',neural=None):
    t=make_program_task(random.Random(seed),relations,arity,kind)
    return t,ProgramDiscoverySession(neural,t.demo,t.target,t.action)

def measure(t,s,side,rel,ctx,noise=0.,rng=None):
    if side=='source':
        obs=observe(t.demo.before,t.demo.action.args[0],t.hidden_source_profiles,
                    ProbeRequest(rel,ctx),noise=noise,rng=rng)
    else:obs=t.observe_target(ProbeRequest(rel,ctx),noise=noise,rng=rng)
    s.update(CrossObservation(side,obs))

def fill(t,s,repeats=2,hide_source=False):
    for side,relations in (('source',s.source_relations),('target',s.relations)):
        for rel in relations:
            for ctx in CONTEXTS:
                if ctx==t.heldout_context and (side=='target' or hide_source):continue
                for i in range(repeats):measure(t,s,side,rel,ctx)

def test_law_grammar_includes_new_high_order_and_is_deduplicated():
    assert 40<=N_LAWS<=100
    assert len({law.truth for law in LAWS})==N_LAWS
    for name in ('xor(c0,c1,c2)','majority(c0,c1,c2)','and(c0,c1,c2)'):
        assert any(x.name==name for x in LAWS)
    assert all(len(x.truth)==8 for x in LAWS)

def test_trained_neural_weights(models):
    n,_=models
    assert isinstance(n,ProgramRecognitionNet)
    assert sum(p.numel() for p in n.parameters())>4000
    assert (ROOT/'checkpoints/twm_v413_program.pt').stat().st_size>4000
    assert n(observation_features({})[None]).shape==(1,N_LAWS)

def test_zero_evidence_is_uncertain_and_no_probe_executed(models):
    t,s=new(neural=models[0]);initial=t.target.copy()
    assert len(s.probe_history)==0
    assert s.decision(t.heldout_context).status=='abstained'
    assert s.hypotheses().probability_unstructured>0
    assert s.neural_hypotheses()
    assert initial==t.target
    assert s.plan(available_source=(),available_target=()) is None

def test_bayesian_program_posterior_moves_with_external_data():
    model=ProgramEvidence(.05)
    law=next(x for x in LAWS if x.name=='xor(c0,c1,c2)')
    h={i:[bit]*3 for i,bit in enumerate(law.truth)}
    p=model.posterior(h)
    assert p.candidates[0][0]==law.name
    assert p.candidates[0][1]>.90
    assert p.probability_unstructured<.08
    assert all((prob>.98 if bit else prob<.02) for prob,bit in zip(p.predicted_bit_probabilities,law.truth))

def test_unobserved_contexts_are_not_asserted_with_certainty():
    m=ProgramEvidence(.05)
    p=m.posterior({i:[1,1,1] for i in (1,3)})
    assert p.probability_unstructured>0
    assert any(.05<v<.95 for v in p.predicted_bit_probabilities)

def test_full_observations_recover_known_pair(models):
    t,s=new(seed=41371,neural=models[0]);fill(t,s,2)
    dec=s.decision(t.heldout_context)
    assert dec.status=='matched',dec.diagnostic
    assert dec.relation==t.hidden_target_for_main
    out=s.predict(models[1],t.heldout_context)
    assert out.status=='predicted' and out.world.facts==t.expected.facts

def test_full_observations_recover_arity4(models):
    t,s=new(seed=41394,relations=3,arity=4,neural=models[0]);fill(t,s,3)
    dec=s.decision(t.heldout_context)
    assert dec.status=='matched',dec.diagnostic
    assert s.predict(models[1],t.heldout_context).world.facts==t.expected.facts

@pytest.mark.parametrize('mode',('source','target'))
def test_external_probe_validation_and_repeats(models,mode):
    t,s=new(neural=models[0]);relation=s.source_main if mode=='source' else s.relations[0]
    c=CONTEXTS[0]
    measure(t,s,mode,relation,c)
    measure(t,s,mode,relation,c)
    assert len(s.measurements[mode][relation][0])==2
    assert len(s.probe_history)==2

@pytest.mark.parametrize('category',('structured','xor3','novel','two_novel','hidden_counterexample'))
def test_generator_does_not_preload_source_profiles(category):
    t,s=new(seed=41384,kind=category)
    assert len(t.source_observations)==0
    assert not s.probe_history
    assert all(not v for v in s.measurements['source'].values())
    assert all(not v for v in s.measurements['target'].values())
    if category in ('novel','two_novel'):
        assert t.hidden_target_for_main is None
    if category=='xor3':
        assert t.hidden_source_profiles[s.source_main] in LAW_TRUTHS

def test_active_plan_respects_unavailable_experiments(models):
    t,s=new(neural=models[0])
    allowed_source=(CONTEXTS[0],CONTEXTS[2])
    allowed_target=(CONTEXTS[0],)
    original=set(t.target.facts)
    for _ in range(10):
        q=s.plan(available_source=allowed_source,available_target=allowed_target)
        assert q.side in ('source','target')
        assert q.context in (allowed_source if q.side=='source' else allowed_target)
        measure(t,s,q.side,q.relation,q.context)
    assert set(t.target.facts)==original
    assert len(s.probe_history)==10

def test_source_holdout_forbidden_obeys_information_limit(models):
    t,s=new(seed=413,neural=models[0]);fill(t,s,3,hide_source=True)
    dec=s.decision(t.heldout_context)
    assert dec.status=='abstained',dec.diagnostic
    assert dec.diagnostic['reason']=='source_law_ambiguous'
    assert s.predict(models[1],t.heldout_context).world.facts==t.target.facts

def test_neural_classifier_is_not_an_oracle(models):
    t,s=new(seed=41391,neural=models[0])
    a=s.neural_hypotheses()
    assert a and sum(x[1] for x in a)<=1.0001
    for c in CONTEXTS[:4]:measure(t,s,'source',s.source_main,c)
    b=s.neural_hypotheses()
    assert a!=b

def test_open_world_multiple_mismatched_laws(models):
    t,s=new(seed=41371,relations=3,kind='two_novel',neural=models[0])
    fill(t,s,3)
    d=s.decision(t.heldout_context)
    assert d.status=='abstained',d
    assert s.predict(models[1],t.heldout_context).world.facts==t.target.facts

def test_unidentifiable_target_law_differs_only_at_forbidden_context():
    t,s=new(seed=41378,kind='structured')
    target_rel=t.hidden_target_for_main
    original=list(t.hidden_target_profiles[target_rel]);idx=CONTEXTS.index(t.heldout_context)
    assert original[idx]==1
    original[idx]=0
    twin=replace(t,hidden_target_profiles={**t.hidden_target_profiles,target_rel:tuple(original)},
                 hidden_target_for_main=None,category='hidden_counterexample',expected=t.target)
    for rel in s.relations:
        for c in CONTEXTS:
            if c==t.heldout_context:continue
            a=t.observe_target(ProbeRequest(rel,c))
            b=twin.observe_target(ProbeRequest(rel,c))
            assert a.before.facts==b.before.facts and a.after.facts==b.after.facts
    assert t.expected.facts!=twin.expected.facts

def test_repeated_contradictory_noisy_evidence_does_not_trigger_false_fact():
    e=ProgramEvidence(.07)
    p=e.posterior({0:[1,0,1,0],3:[0,1]})
    assert 0<p.predicted_bit_probabilities[0]<1
    assert 0<p.probability_unstructured<1

def test_inference_imports_neither_generator_nor_hidden_profiles():
    import twm_v413.model as m
    src=inspect.getsource(m)
    assert 'from twm_v413.data import' not in src
    assert 'hidden_source_profiles' not in src
    assert 'hidden_target_profiles' not in src

def test_invalid_mode_or_noise_raises():
    with pytest.raises(ValueError):ProgramEvidence(noise=.5)
    with pytest.raises(ValueError):ProgramEvidence(grammar_mass=1)
    with pytest.raises(ValueError):ProgramEvidence().posterior({9:[1]})
