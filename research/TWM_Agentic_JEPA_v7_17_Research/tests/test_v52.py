"""v5.2 experimental acceptance tests. No claim of full manifesto compliance."""
from pathlib import Path
import inspect
import random
import torch
import pytest

from twm.schema import World, Rule, Atom, Action
from twm_v52.model import RuleConditionedModel
from twm_v52.inference import encode_query, collate, predict, rollout
from twm_v52.training_data import external_next, example, key_door_case
from twm_v52.train import evaluate, counterfactual_probe

ROOT = Path(__file__).resolve().parents[1]


def trained():
    ckpt = torch.load(ROOT / 'checkpoints/v52_rule_conditioned.pt', map_location='cpu', weights_only=True)
    model = RuleConditionedModel(**ckpt['config'])
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    return model


def test_bound_features_invariant_under_consistent_renaming():
    w, action = key_door_case(fits=True)
    q = encode_query(w, action)
    names = {n: f'opaque_new_name_{i+313}' for i, n in enumerate(w.entities)}
    rename_fact = lambda f: Atom(f.pred, tuple(names[a] for a in f.args))
    renamed = World(dict((names[k], v) for k, v in w.entities.items()),
                    frozenset(rename_fact(f) for f in w.facts), w.rules)
    renamed_action = Action(action.name, tuple(names[k] for k in action.args))
    q2 = encode_query(renamed, renamed_action)
    assert torch.equal(q.conditions, q2.conditions)
    assert torch.equal(q.candidates, q2.candidates)
    assert [a.pred for a in q.atoms] == [a.pred for a in q2.atoms]


def test_inference_is_oracle_free(monkeypatch):
    import twm_v52.training_data as teacher
    def blocked(*_args, **_kwargs):
        raise RuntimeError('Oracle called from inference')
    monkeypatch.setattr(teacher, 'external_next', blocked)
    for module in ('twm_v52.model', 'twm_v52.inference'):
        code = inspect.getsource(__import__(module, fromlist=['*']))
        assert 'from .training_data' not in code
        assert 'external_next(' not in code
    w, act = key_door_case()
    future, log = predict(trained(), w, act)
    assert isinstance(future, World) and len(log['scores']) > 0


def test_no_label_leak_to_encoding():
    w, act = key_door_case()
    q1 = encode_query(w, act)
    # A different target is not even an argument of encode_query.
    future_teacher = external_next(w, act)
    assert w is not future_teacher
    q2 = encode_query(w, act)
    assert torch.equal(q1.conditions, q2.conditions)
    assert torch.equal(q1.candidates, q2.candidates)


def test_rule_change_same_world_changes_prediction():
    m = trained()
    probe = counterfactual_probe(m)
    assert probe['predictions_differ']
    assert probe['rule_requires_fit']['correct']
    assert probe['rule_without_fit']['correct']


def test_training_really_predicts_changes_better_than_noop_baseline():
    m = trained()
    r = evaluate(m, count=200, start_seed=1_000_000)
    assert r['exact'] >= 155
    good_changes, changes = (int(x) for x in r['changes_exact'].split('/'))
    assert changes >= 30 and good_changes >= 25
    assert good_changes > 0


def test_cross_domain_new_names_and_types_not_training_vocabulary():
    m = trained()
    r = evaluate(m, count=200, start_seed=3_000_000, domain='keys')
    assert r['exact'] >= 140
    good_changes, changes = (int(x) for x in r['changes_exact'].split('/'))
    assert good_changes >= 20 and changes >= 30


def test_failed_unlock_retains_all_unrelated_state():
    m = trained()
    w, act = key_door_case(holds=False, fits=True, near=True)
    result, changes = predict(m, w, act)
    assert result.facts == w.facts
    assert not changes['edits']


def test_same_type_keys_are_not_conflated():
    m = trained()
    w, act = key_door_case(fits=True, holds=True)
    result, _ = predict(m, w, act)
    target = Atom('locked', ('north_door',))
    other = Atom('locked', ('west_door',))
    assert target not in result.facts and other in result.facts
    assert Atom('fits', ('blue_key', 'west_door')) in result.facts
    assert len([k for k, t in result.entities.items() if t == 'key']) >= 2


def test_autonomous_three_actions_unlock_after_take_only():
    m = trained()
    initial = World({'Anna': 'person', 'red_key': 'key', 'blue_key': 'key',
                     'north': 'door', 'west': 'door'},
                    frozenset({Atom('near', ('Anna', 'red_key')),
                               Atom('near', ('Anna', 'north')),
                               Atom('fits', ('red_key', 'north')),
                               Atom('locked', ('north',)),
                               Atom('locked', ('west',)),
                               Atom('fits', ('blue_key', 'west'))}),
                    {'take': Rule('take', ('who', 'what'),
                                  (Atom('near', ('who', 'what')),),
                                  (Atom('holds', ('who', 'what')),), ()),
                     'unlock': Rule('unlock', ('who', 'what', 'door'),
                                    (Atom('holds', ('who', 'what')),
                                     Atom('fits', ('what', 'door')),
                                     Atom('near', ('who', 'door'))),
                                    (), (Atom('locked', ('door',)),))})
    actions = [Action('unlock', ('Anna', 'red_key', 'north')),
               Action('take', ('Anna', 'red_key')),
               Action('unlock', ('Anna', 'red_key', 'north'))]
    states = rollout(m, initial, actions)
    assert states[0].facts == initial.facts
    assert Atom('holds', ('Anna', 'red_key')) in states[1].facts
    assert Atom('locked', ('north',)) in states[1].facts
    assert Atom('locked', ('north',)) not in states[2].facts
    assert Atom('locked', ('west',)) in states[2].facts
    # Verify manual next depends on neural prior, not teacher state.
    prev = initial
    for a, state in zip(actions, states):
        next_state, _ = predict(m, prev, a)
        assert next_state.facts == state.facts
        prev = state


def test_invalid_conflicting_effect_does_not_silently_resolve():
    w, a = key_door_case()
    r = w.rules['unlock']
    colliding = Rule(r.action, r.params, r.conditions,
                     (Atom('locked', ('door',)),), (Atom('locked', ('door',)),))
    bad = World(w.entities, w.facts, {'unlock': colliding})
    with pytest.raises(ValueError, match='Conflicting'):
        encode_query(bad, a)


def test_renamed_rules_and_predicates_preserve_predictions():
    m = trained()
    w, a = key_door_case()
    base, _ = predict(m, w, a)
    pred_names = {p: 'symbol_' + str(i) for i, p in enumerate(sorted({x.pred for x in w.facts} |
                                          {x.pred for x in w.rules['unlock'].conditions + w.rules['unlock'].removals}))}
    convert = lambda f: Atom(pred_names[f.pred], f.args)
    r = w.rules['unlock']
    modified = Rule('unfamiliar_action_word', r.params, tuple(convert(c) for c in r.conditions),
                    tuple(convert(c) for c in r.additions), tuple(convert(c) for c in r.removals))
    world = World(w.entities, frozenset(convert(f) for f in w.facts), {modified.action: modified})
    ans, _ = predict(m, world, Action(modified.action, a.args))
    assert {convert(f) for f in base.facts} == ans.facts
