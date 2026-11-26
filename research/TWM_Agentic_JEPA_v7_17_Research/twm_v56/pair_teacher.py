"""Oracle only for supervised samples and assessment. Not imported by runtime."""
from itertools import product
from twm.schema import Atom
from .pair_world import validate_pair


def reference_next_pair(world,action):
    rule=validate_pair(world,action)
    facts=set(world.facts)
    for values in product(sorted(world.entities),repeat=2):
        env=dict(zip(rule.params+rule.free_vars,action.args+values))
        def ground(t):return Atom(t.pred,tuple(env[a] for a in t.args))
        if all(ground(c) in world.facts for c in rule.conditions):
            for r in rule.removals:facts.discard(ground(r))
            for a in rule.additions:facts.add(ground(a))
    return world.with_facts(facts)
