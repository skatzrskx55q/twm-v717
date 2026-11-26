"""Checks for bounded rule discovery (distinct from old closed-world choice)."""
from __future__ import annotations
import inspect
from pathlib import Path
import pytest
import torch
from twm.schema import World,Action,Atom
from twm_v30.model import load as load_transition,predict
from twm_v33.active import Probe
from twm_v34 import induce,bootstrap
from twm_v34.data import generate

@pytest.fixture(scope='module')
def ranker():
    torch.set_num_threads(1)
    return induce.load_ranker('checkpoints/twm_v34_ranker.pt')

@pytest.fixture(scope='module')
def transition():return load_transition()

@pytest.fixture(scope='module')
def episode():return generate(34953,challenge=True)


def test_observations_do_not_embed_hidden_rules(episode):
    assert all(not o.before.rules and not o.after.rules for o in episode.observations)
    assert episode.truth.action == episode.observations[0].action.name


def test_oracle_not_imported_in_inference():
    for klass in (induce.HypothesisRanker,bootstrap.suggest_validation):
        source=Path(inspect.getfile(klass)).read_text()
        assert 'from twm.oracle' not in source
        assert 'import twm.oracle' not in source


def test_candidate_set_contains_unprovided_law(episode):
    options=induce.propose(episode.observations)
    truth=induce._candidate_key(episode.truth)
    assert truth in {induce._candidate_key(r) for r in options}
    assert all(not o.before.rules for o in episode.observations)
    assert all(a.pred.startswith('world_') for r in options for a in r.additions)


def test_neural_ranker_load_and_predict(ranker,episode):
    ans=induce.rank_hypotheses(episode.observations,ranker,top_k=5)
    assert ans.status=='candidate_hypotheses'
    assert len(ans.ranked)==5 and ans.generated_count>=5
    assert induce._candidate_key(ans.ranked[0][1])==induce._candidate_key(episode.truth)


def test_symbolic_control_with_same_inputs(episode):
    answer=induce.rank_hypotheses(episode.observations,method='mdl',top_k=5)
    assert len(answer.ranked)==5 and answer.generated_count>0


def test_neural_future_transition_new_rule(episode,ranker,transition):
    inferred=induce.rank_hypotheses(episode.observations,ranker,top_k=1).ranked[0][1]
    before,action,truepost,valid=episode.held_out[0]
    world=World(before.entities,before.facts,{action.name:inferred})
    result=predict(transition,world,action)
    assert result.valid==valid and result.state.facts==truepost.facts


def test_unseen_arity_three_to_four_can_be_proposed():
    for seed in (34953,34956,34959):
        episode=generate(seed,challenge=True)
        assert len(episode.truth.params)>=3
        assert len(induce.propose(episode.observations))>0


def test_observation_order_independent(ranker,episode):
    a=induce.rank_hypotheses(episode.observations,ranker,top_k=1)
    b=induce.rank_hypotheses(list(reversed(episode.observations)),ranker,top_k=1)
    assert induce._candidate_key(a.ranked[0][1])==induce._candidate_key(b.ranked[0][1])


def test_entity_rename_invariant(ranker,episode):
    rename={a:'new_id_'+str(i) for o in episode.observations for a in o.action.args for i in (len(a),)}
    # Every source ID is unique, so a deterministic bijection suffices.
    rename={a:'ID_'+str(i) for i,a in enumerate(sorted(rename))}
    def rename_atom(a):return Atom(a.pred,tuple(rename.get(x,x) for x in a.args))
    def rename_world(w):return World({rename.get(a,a):v for a,v in w.entities.items()},
                                      frozenset(rename_atom(f) for f in w.facts),{})
    obs=[induce.Observation(rename_world(o.before),
                           Action(o.action.name,tuple(rename[a] for a in o.action.args)),
                           rename_world(o.after),o.attempted,o.succeeded)
         for o in episode.observations]
    first=induce.rank_hypotheses(episode.observations,ranker,top_k=1)
    after=induce.rank_hypotheses(obs,ranker,top_k=1)
    assert induce._candidate_key(first.ranked[0][1])==induce._candidate_key(after.ranked[0][1])


def test_missing_evidence_rejected():
    ep=generate(34953)
    with pytest.raises(ValueError,match='successful intervention'):
        induce.propose([o for o in ep.observations if not o.attempted])


def test_single_success_is_insufficient(ranker):
    ep=generate(34953)
    obs=[o for o in ep.observations if o.attempted and o.succeeded][:1]
    ans=induce.rank_hypotheses(obs,ranker)
    assert ans.status=='insufficient_evidence'


def test_mismatched_signature_rejected():
    a=generate(34880).observations[0]
    b=generate(34881).observations[0]
    with pytest.raises(ValueError,match='action signature'):
        induce.propose([a,b])


def test_off_action_object_effect_not_invented():
    ep=generate(34953)
    obs=ep.observations
    for rule in induce.propose(obs):
        assert all(all(a in rule.params for a in atom.args)
                   for atom in rule.additions+rule.removals)


def test_generator_respects_type_contract():
    ep=generate(34953)
    o=ep.observations[0]
    with pytest.raises(ValueError):
        induce.Observation(o.before,o.action,o.after,True,None)
    with pytest.raises(ValueError):
        induce.Observation(o.before,o.action,o.after,False,True)


def test_active_planner_receives_competing_candidates(ranker,transition,episode):
    testworld=episode.held_out[0][0]
    probe=Probe('check',episode.held_out[0][1])
    outcome=bootstrap.suggest_validation(episode.observations,testworld,
                                         [probe],ranker,transition,top_k=4,budget=10.)
    assert outcome.learner is not None
    assert len(outcome.learner.hypotheses)==4
    assert outcome.status in {'informative','unidentifiable'}


def test_active_requires_no_hidden_rule(ranker,transition):
    ep=generate(34953)
    o=ep.observations[0]
    with pytest.raises(ValueError,match='hide.*world rules'):
        induce.Observation(World(o.before.entities,o.before.facts,{ep.truth.action:ep.truth}),
                            o.action,o.after,o.attempted,o.succeeded)


def test_checkpoint_format_and_dimensions(ranker):
    assert ranker.width>0 and induce.FEATURE_DIM==16
    with torch.no_grad():
        assert ranker(torch.zeros(2,16)).shape==(2,)
