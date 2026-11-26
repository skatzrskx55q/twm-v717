"""Held-out research diagnostics (never imported by predictor/model)."""
from dataclasses import replace
import json
from pathlib import Path

from twm.schema import World, Rule
from .training_data import example, external_next
from .inference import predict


def law_counterfactuals(model, count=100, seed=5_000_000):
    """Same state/action; *only* rule conjunction is changed.

    Pair construction uses ground-truth interpreter solely in this *evaluation*
    module, never to modify a model prediction.
    """
    attempts = 0
    compared = 0
    distinct_expected = 0
    both_correct = 0
    predictions_differ = 0
    a_correct = b_correct = 0
    while compared < count and attempts < count * 100:
        w, action = example(seed + attempts, force_fire=False)
        attempts += 1
        rule = w.rules[action.name]
        if not rule.conditions:
            continue
        from twm.schema import bind_pattern
        # Remove any unsatisfied premises from the *law*, not the world.
        narrowed = tuple(c for c in rule.conditions if bind_pattern(c, rule, action) in w.facts)
        if len(narrowed) == len(rule.conditions):
            continue
        alt_rule = replace(rule, conditions=narrowed)
        alt_world = World(w.entities, w.facts, {action.name: alt_rule})
        expected_a = external_next(w, action)
        expected_b = external_next(alt_world, action)
        if expected_a.facts == expected_b.facts:
            continue
        p_a, _ = predict(model, w, action)
        p_b, _ = predict(model, alt_world, action)
        compared += 1
        distinct_expected += 1
        a_correct += (p_a.facts == expected_a.facts)
        b_correct += (p_b.facts == expected_b.facts)
        both_correct += (p_a.facts == expected_a.facts and p_b.facts == expected_b.facts)
        predictions_differ += (p_a.facts != p_b.facts)
    if compared < count:
        raise RuntimeError(f'Only {compared} paired probes after {attempts} examples')
    return {'pairs': compared, 'law_only_contrast_pairs': distinct_expected,
            'both_exact': both_correct, 'original_exact': a_correct,
            'changed_law_exact': b_correct, 'different_predictions': predictions_differ}
