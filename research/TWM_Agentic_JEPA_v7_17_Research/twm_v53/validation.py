"""Frozen-weight diagnostics on seed intervals unused in training/curriculum tuning.

This module is evaluation-only; predictions never receive oracle outputs.
"""
from dataclasses import replace
import torch
from twm.schema import World, Rule, Atom
from twm_v52.training_data import external_next, example
from .stress import unseen_grammar, assess
from .inference import predict, rollout
from .train import evaluate  # also evaluation only


@torch.no_grad()
def address_counterfactuals(model, count=100, start_seed=8_000_000):
    attempts = compared = both = left = right = altered = 0
    while compared < count and attempts < count * 100:
        w, action = unseen_grammar(start_seed + attempts, max_arity=4,
                                   variable_count=4, force=True)
        attempts += 1
        original = w.rules[action.name]
        # Replace exactly ONE effect-address variable, keeping its predicate,
        # polarity, condition list, the world and the action unchanged.
        if original.additions:
            old_effect = original.additions[0]
            mode = 'add'
        elif original.removals:
            old_effect = original.removals[0]
            mode = 'remove'
        else:
            continue
        old_role = old_effect.args[0]
        next_role = original.params[(original.params.index(old_role) + 1) % len(original.params)]
        new_effect = Atom(old_effect.pred, (next_role, *old_effect.args[1:]))
        if new_effect == old_effect:
            continue
        if mode == 'add':
            alternative = replace(original, additions=(new_effect, *original.additions[1:]))
        else:
            alternative = replace(original, removals=(new_effect, *original.removals[1:]))
        alt = World(w.entities, w.facts, {action.name: alternative})
        target0, target1 = external_next(w, action), external_next(alt, action)
        if target0.facts == target1.facts:
            continue
        pred0, _ = predict(model, w, action)
        pred1, _ = predict(model, alt, action)
        ok0, ok1 = pred0.facts == target0.facts, pred1.facts == target1.facts
        compared += 1
        left += int(ok0)
        right += int(ok1)
        both += int(ok0 and ok1)
        altered += int(pred0.facts != pred1.facts)
    if compared != count:
        raise RuntimeError(f'Only {compared}/{count} address-only contrasts')
    return {'pairs':compared, 'both_exact':both, 'original_exact':left,
            'changed_address_exact':right, 'different_predictions':altered}


def eval_frozen(model):
    return {'new_generic_200':evaluate(model, start_seed=10_000_000, count=200),
            'new_keys_200':evaluate(model, start_seed=11_000_000, count=200, domain='keys'),
            'new_stress2_200':assess(model, count=200, seed=9_000_000,
                                    max_arity=2, variable_count=3),
            'new_stress4_200':assess(model, count=200, seed=9_000_000,
                                    max_arity=4, variable_count=4),
            'address_counterfactuals_100':address_counterfactuals(model, count=100)}
