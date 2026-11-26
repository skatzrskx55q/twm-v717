"""v3.8 regression and negative tests; train/eval environment is isolated."""
import pytest,torch
from twm.schema import Atom
from twm_v38.model import TABLE,HYPOTHESES,MODES,extract,neural_infer,symbolic_infer,propose_probe,MultiFactorNet
from twm_v38.data import generate
from twm_v38.active import ActiveSession


def test_hypothesis_grammar_uniqueness():
    assert len(TABLE)==len(HYPOTHESES)==17
    assert len(set(TABLE))==len(TABLE)
    assert all(row[0]==0 and row[-1]==1 for row in TABLE)

def test_observations_are_remote():
    w=generate(38011,6,7)
    remote=w.effects[0].args[0]
    assert remote not in w.action.args
    assert any(a.args[-1]==remote for a in w.base_facts)
    o=w.trial((True,True,True))
    assert all(atom in o.after.facts for atom in w.effects)

def test_passive_confounding_is_unidentifiable():
    w=generate(38012)
    o=w.passive()
    evidence=extract(o,w.ctx)
    # Same support for all hypotheses: 000 is absent and 111 is present.
    assert len(evidence.templates)==len(w.effects)
    assert all(tuple(tuple(x) for x in c)[0]==(0,2) for c in evidence.counts)
    assert all(tuple(tuple(x) for x in c)[7]==(2,2) for c in evidence.counts)

def test_interventions_distinguish_all_mechanisms():
    w=generate(38013,17)
    # Force each mechanism once. Data ORACLE stays restricted to this test.
    w.labels=tuple(range(17))
    obs=[w.trial(mode,100+j) for j,mode in enumerate(MODES)]
    ev,post=symbolic_infer(obs,w.ctx)
    assert len(ev.templates)==17
    inferred={atom:max(range(17),key=lambda j:p[j]) for (_,atom),p in zip(ev.templates,post)}
    assert all(inferred[atom]==i for i,atom in enumerate(w.effects))

def test_candidate_pool_does_not_contain_unobserved_change():
    w=generate(38014)
    obs=[w.trial((False,False,False))]
    # extract's _validate requires a successful attempted transition.
    with pytest.raises(ValueError):extract(obs,w.ctx)

def test_distinct_contexts_required():
    w=generate(38015)
    with pytest.raises(ValueError):extract(w.passive(),(w.ctx[0],w.ctx[0]))

def test_graph_length_and_identifier_invariance_of_evidence():
    a=generate(38016,5,2); b=generate(38017,5,8)
    b.labels=a.labels
    e1=extract(a.passive(),a.ctx);e2=extract(b.passive(),b.ctx)
    assert torch.allclose(e1.features,e2.features)

def test_planner_no_external_transition():
    p=[[1/17]*17 for _ in range(5)]
    mode,scores=propose_probe(p,exclude=((False,False,False),(True,True,True)))
    assert mode not in ((False,False,False),(True,True,True)) and scores

def test_probe_abstains_when_no_action_is_available():
    w=generate(38018)
    session=ActiveSession(MultiFactorNet(),w.ctx,w.passive())
    assert session.ask(allowed=()) is None

def test_inference_does_not_import_training_oracle():
    import sys
    from pathlib import Path
    code=Path(__file__).resolve().parents[1]/'twm_v38/model.py'
    active=Path(__file__).resolve().parents[1]/'twm_v38/active.py'
    assert 'from .data' not in code.read_text()
    assert 'from .data' not in active.read_text()

def test_neural_shapes():
    w=generate(38020,9)
    ev,ps=neural_infer(w.passive(),w.ctx,MultiFactorNet())
    assert ev.features.shape==(9,24)
    assert len(ps)==9 and len(ps[0])==17

def test_out_of_grammar_parity_is_detected_with_interventions():
    from twm.schema import World
    from twm_v34.induce import Observation
    from twm_v38.model import hypothesis_fit
    w=generate(38122,1)
    cases=[]
    for i,mode in enumerate(MODES):
        before=w.trial(mode,100+i).before
        # Evaluation only: hidden mechanism XOR(A,C1,C2) is excluded from 17.
        after=set(before.facts)
        if sum(map(int,mode))%2:after.add(w.effects[0])
        cases.append(Observation(before,w.action,World(dict(w.entities),frozenset(after),{}),
                                 mode[0],True if mode[0] else None))
    ev=extract(cases,w.ctx)
    score=hypothesis_fit(ev)
    assert len(score)==1 and next(iter(score.values()))>=.125


def test_known_mechanism_is_not_flagged_as_out_of_grammar():
    from twm_v38.model import hypothesis_fit
    w=generate(38123,3)
    obs=[w.trial(mode,100+i) for i,mode in enumerate(MODES)]
    assert all(score==0 for score in hypothesis_fit(extract(obs,w.ctx)).values())


def test_active_session_requires_external_observation():
    w=generate(38124)
    session=ActiveSession(MultiFactorNet(),w.ctx,w.passive())
    initial_len=len(session.observations)
    request=session.ask()
    assert request is not None
    assert len(session.observations)==initial_len # proposing is not executing
    session.observe(w.trial((request.action_attempted,request.context1,request.context2),404))
    assert len(session.observations)==initial_len+1
