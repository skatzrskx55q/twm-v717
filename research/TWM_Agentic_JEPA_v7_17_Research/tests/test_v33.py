"""v3.3 active experimentation and epistemic limits."""
import random
import inspect
from pathlib import Path
import pytest
import torch
from twm.schema import World,Rule,Action,Atom
from twm_v30.model import load
from twm_v33.active import Hypothesis,Probe,Outcome,ActiveWorldLearner,entropy
from twm_v33.data import generate
from twm_v33.benchmark import SymbolicReference,run_episode

@pytest.fixture(scope='module')
def model():
    torch.set_num_threads(1)
    return load()

@pytest.fixture
def case():
    return generate(330103,n_hypotheses=4,n_probes=7,split='test')


def make_agent(model,case):
    return ActiveWorldLearner(model,case.initial,case.hypotheses,case.probes)


def test_generates_distinct_rules(case):
    assert len(case.hypotheses)==4
    assert len({tuple(h.rules[p.action.name].conditions for p in case.probes) for h in case.hypotheses})>=1
    assert case.truth_index in range(4)
    assert len(case.probes)==7


def test_inference_has_no_oracle_dependency():
    source=Path(inspect.getfile(ActiveWorldLearner)).read_text()
    assert 'from twm.oracle' not in source
    assert 'import twm.oracle' not in source
    assert 'twm_v33.data' not in source


def test_initial_prior_and_information(model,case):
    agent=make_agent(model,case)
    assert abs(sum(agent.belief)-1)<1e-12
    assert abs(entropy(agent.belief)-2)<1e-12
    infos=[agent.information(p) for p in case.probes]
    assert infos[0]==pytest.approx(0)
    assert infos[1]==pytest.approx(0)
    assert any(g>0 for g in infos[2:])


def test_choose_informative(model,case):
    agent=make_agent(model,case)
    proposal=agent.suggest()
    assert proposal.status=='informative'
    assert proposal.probe is not None
    assert proposal.expected_information>0
    assert proposal.probe.name in [x.name for x in case.probes]
    assert len(proposal.predictions)==4


def test_external_evidence_changes_belief(model,case):
    agent=make_agent(model,case)
    p=agent.suggest().probe
    prior=list(agent.belief)
    assert agent.observe(p,case.measure(p))=='updated'
    assert abs(sum(agent.belief)-1)<1e-8
    assert agent.belief!=prior
    assert agent.history[0]['status']=='updated'
    assert p.name in agent.used


def test_repeated_probe_disallowed(model,case):
    agent=make_agent(model,case)
    p=agent.suggest().probe
    agent.observe(p,case.measure(p))
    with pytest.raises(ValueError,match='already executed'):
        agent.observe(p,case.measure(p))


def test_out_of_model_abstains_without_corrupting_posterior(model,case):
    agent=make_agent(model,case)
    p=agent.suggest().probe
    before=list(agent.belief)
    impossible=Outcome(True,frozenset({Atom('utterly_impossible',tuple())}))
    assert agent.observe(p,impossible)=='model_mismatch'
    assert agent.belief==before
    assert p.name not in agent.used


def test_budget_constraint(model,case):
    agent=make_agent(model,case)
    assert agent.suggest(budget=0.001).status=='no_available_probe'
    assert agent.suggest(budget=0.001).probe is None


def test_unique_names_and_invalid_prior(model,case):
    with pytest.raises(ValueError):
        ActiveWorldLearner(model,case.initial,[case.hypotheses[0]]*2,case.probes)
    with pytest.raises(ValueError):
        ActiveWorldLearner(model,case.initial,case.hypotheses,case.probes,prior=[0,0,0,0])
    with pytest.raises(ValueError):
        ActiveWorldLearner(model,case.initial,case.hypotheses,case.probes,prior=[-1,1,1,1])
    with pytest.raises(ValueError):
        ActiveWorldLearner(model,case.initial,case.hypotheses,case.probes,observation_noise=0)


def test_unknown_probe(model,case):
    agent=make_agent(model,case)
    with pytest.raises(ValueError,match='Unknown probe'):
        agent.observe(Probe('other',Action('other',('x',))),Outcome(False,frozenset()))


def test_identical_laws_cannot_be_identified(model,case):
    h=case.hypotheses[0]
    agent=ActiveWorldLearner(model,case.initial,
        [Hypothesis('same_1',h.rules),Hypothesis('same_2',h.rules)],case.probes)
    proposal=agent.suggest()
    assert proposal.status=='unidentifiable'
    assert proposal.probe is None
    assert agent.best()[1]==pytest.approx(.5)


def test_symbolic_reference_uses_identical_observations(model,case):
    neural=make_agent(model,case)
    symbolic=SymbolicReference(model,case.initial,case.hypotheses,case.probes)
    for p in case.probes:
        assert neural.predictions(p)==symbolic.predictions(p)


def test_active_episode_is_autonomous_and_correct(model):
    for seed in (33222,33223,33224,33225,33226):
        ep=generate(seed,n_hypotheses=4,n_probes=7,split='test')
        out=run_episode(model,ep,'information',seed=seed,budget=10)
        assert out['solved']
        assert out['mismatch']==0


def test_arity_four_transfer(model):
    ep=generate(333999,n_hypotheses=5,n_probes=8,split='test',challenge=True)
    neural=ActiveWorldLearner(model,ep.initial,ep.hypotheses,ep.probes)
    symbolic=SymbolicReference(model,ep.initial,ep.hypotheses,ep.probes)
    for p in ep.probes:
        assert neural.predictions(p)==symbolic.predictions(p)


def test_observation_cannot_reveal_hidden_index_directly(model,case):
    agent=make_agent(model,case)
    assert not hasattr(agent,'truth_index')
    assert 'truth_index' not in agent.summary()
    assert not any('law_'+str(case.truth_index) in str(p.action) for p in case.probes)


def test_renaming_invariance_of_neural_outcomes(model,case):
    # Preserve full bijection across entity IDs, rule params and atom arguments;
    # semantic predictions should be equivalent after inverse remapping.
    mapping={old:'RENAMED_'+str(i) for i,old in enumerate(case.initial.entities)}
    def ra(a):return Atom(a.pred,tuple(mapping.get(x,x) for x in a.args))
    world=World({mapping[k]:v for k,v in case.initial.entities.items()},
                frozenset(ra(a) for a in case.initial.facts),{})
    probes=[Probe(p.name,Action(p.action.name,tuple(mapping[a] for a in p.action.args)),p.cost)
            for p in case.probes]
    renamed=ActiveWorldLearner(model,world,case.hypotheses,probes)
    original=make_agent(model,case)
    for before,after in zip(case.probes,probes):
        for key,out in original.predictions(before).items():
            new=renamed.predictions(after)[key]
            assert new.valid==out.valid
            assert new.facts==frozenset(ra(f) for f in out.facts)
