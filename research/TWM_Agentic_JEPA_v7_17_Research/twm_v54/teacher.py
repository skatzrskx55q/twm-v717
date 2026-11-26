"""External deterministic reference transitions for training / evaluation ONLY.

Intentionally NOT imported by model.py or inference.py. The teacher is the
source of supervised learning labels, not part of the neural inference graph.
"""
from .world import validate, instantiate


def reference_selected(world, action):
    rule = validate(world, action)
    return tuple(target for target in sorted(world.entities)
                 if all(instantiate(c, rule, action, target) in world.facts
                        for c in rule.conditions))


def reference_next(world, action):
    rule = validate(world, action)
    facts = set(world.facts)
    for target in reference_selected(world, action):
        for template in rule.removals:
            facts.discard(instantiate(template, rule, action, target))
        for template in rule.additions:
            facts.add(instantiate(template, rule, action, target))
    return world.with_facts(facts)
