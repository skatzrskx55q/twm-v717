"""SYNTHETIC ENVIRONMENT ONLY. Never imported by inference or model.

The reference transition is explicitly symbolic and confined to data/metrics;
it is not a component of the trained model's inference graph.
"""
import random
from twm.schema import Atom, Rule, World, Action, bind_pattern


def external_next(world: World, action: Action):
    """Teacher rule interpreter for supervised targets and evaluation only."""
    rule = world.rules.get(action.name)
    if rule is None:
        return world.copy()
    if len(rule.params) != len(action.args):
        raise ValueError('Action arity mismatch')
    if not all(bind_pattern(clause, rule, action) in world.facts for clause in rule.conditions):
        return world.copy()
    after = set(world.facts)
    after.difference_update(bind_pattern(atom, rule, action) for atom in rule.removals)
    after.update(bind_pattern(atom, rule, action) for atom in rule.additions)
    return world.with_facts(after)


def example(seed: int, *, rename=False, n_extra=3, domain='generic', force_fire=None):
    """Create random world/rule/action, including counterfactual law variants.

    Rule variable roles can be permuted, current-fact truth independently
    varied, and arbitrary distractor entities/facts introduced. All entity and
    predicate symbols are data, not a finite neural ontology.
    """
    rng = random.Random(seed)
    ids = [f'entity_{i}' for i in range(3 + n_extra)]
    if rename:
        ids = [f'X{seed}_{i * 37 + 11}' for i in range(3 + n_extra)]
    entity_types = ('person', 'key', 'door') if domain == 'keys' else ('kind_a', 'kind_b', 'kind_c')
    entities = {name: entity_types[i % 3] for i, name in enumerate(ids)}
    # The three variables are roles in this action, not special fixed object IDs.
    roles = ('agent', 'tool', 'target')
    action = Action('unlock' if domain == 'keys' else 'operate', tuple(ids[:3]))
    if domain == 'keys':
        prereqs = [Atom('holds', ('agent', 'tool')), Atom('fits', ('tool', 'target')),
                   Atom('near', ('agent', 'target')), Atom('ready', ('target',))]
        possible_edits = [Atom('locked', ('target',)), Atom('opened', ('target',)),
                          Atom('marked', ('tool',))]
    else:
        prefix = f'pred_{seed * 13}' if rename else 'predicate'
        prereqs = [Atom(prefix + '_' + str(i), pair) for i, pair in enumerate((
            ('agent', 'tool'), ('tool', 'target'), ('agent', 'target'), ('target',)))]
        possible_edits = [Atom(prefix + '_effect_' + str(i), pair) for i, pair in enumerate((
            ('target',), ('agent', 'tool'), ('tool',)))]
    rng.shuffle(prereqs)
    conditions = tuple(prereqs[:rng.randrange(0, 5)])
    # Change a law without changing state/action by choosing its conditions.
    rng.shuffle(possible_edits)
    chosen_effects = possible_edits[:rng.randint(1, 3)]
    additions, removals = [], []
    for effect in chosen_effects:
        (additions if rng.random() < .5 else removals).append(effect)
    rule = Rule(action.name, roles, conditions, tuple(additions), tuple(removals))
    facts = set()
    # Force a balanced actionable/not-actionable training curriculum. Do not
    # balance the held-out distribution: its base rate is part of the report.
    withheld = rng.choice(conditions) if conditions and force_fire is False else None
    for clause in prereqs:
        present = (clause in conditions) if force_fire is True else rng.random() < .5
        if clause == withheld:
            present = False
        if present:
            facts.add(bind_pattern(clause, rule, action))
    for effect in possible_edits:
        if force_fire is True and effect in chosen_effects:
            present = effect in removals  # edit will change this fact
        else:
            present = rng.random() < .5
        if present:
            facts.add(bind_pattern(effect, rule, action))
    # Distractor facts of exactly the same predicates, but on other instances.
    for clause in prereqs + possible_edits:
        arity = len(clause.args)
        if rng.random() < .65:
            vals = tuple(rng.choice(ids[3:] or ids) for _ in range(arity))
            facts.add(Atom(clause.pred, vals))
    world = World(entities, frozenset(facts), {action.name: rule})
    return world, action


def key_door_case(*, fits=True, holds=True, near=True, require_fit=True, locked=True,
                  reverse_order=False, names=None, extra_keys=2):
    """Readable nontrivial world: repeated keys/doors + variable current law."""
    actor, key, door, other_key, other_door = names or ('Anna', 'red_key', 'north_door', 'blue_key', 'west_door')
    entities = {actor: 'person', key: 'key', door: 'door', other_key: 'key', other_door: 'door'}
    for i in range(extra_keys):
        entities[f'other_key_{i}'] = 'key'
    if reverse_order:
        entities = dict(reversed(tuple(entities.items())))
    facts = {Atom('locked', (other_door,)), Atom('fits', (other_key, other_door))}
    if locked:
        facts.add(Atom('locked', (door,)))
    if holds:
        facts.add(Atom('holds', (actor, key)))
    if fits:
        facts.add(Atom('fits', (key, door)))
    if near:
        facts.add(Atom('near', (actor, door)))
    conditions = [Atom('holds', ('who', 'key')), Atom('near', ('who', 'door'))]
    if require_fit:
        conditions.append(Atom('fits', ('key', 'door')))
    rule = Rule('unlock', ('who', 'key', 'door'), tuple(conditions), tuple(),
                (Atom('locked', ('door',)),))
    return World(entities, frozenset(facts), {'unlock': rule}), Action('unlock', (actor, key, door))
