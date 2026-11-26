"""GROUND-TRUTH LABEL GENERATOR. Must never be imported by twm.model or inference.
The semantics here are generic declarative matching; this is NOT the TWM model.
"""
from .schema import World, Action, bind_pattern, validate_world


def step(world: World, action: Action):
    """Oracle transition used exclusively to generate training/evaluation labels."""
    validate_world(world, action)
    rule = world.rules.get(action.name)
    if rule is None or len(rule.params) != len(action.args):
        return world.copy(), False
    conditions = [bind_pattern(atom, rule, action) for atom in rule.conditions]
    if not all(cond in world.facts for cond in conditions):
        return world.copy(), False
    facts = set(world.facts)
    for effect in rule.removals:
        facts.discard(bind_pattern(effect, rule, action))
    for effect in rule.additions:
        facts.add(bind_pattern(effect, rule, action))
    return world.with_facts(facts), True
