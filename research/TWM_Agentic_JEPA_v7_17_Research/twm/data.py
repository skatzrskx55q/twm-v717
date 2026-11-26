"""Randomized synthetic worlds. Simulator is for labeling/testing ONLY."""
import random
from .schema import Atom as A, Rule, Action, World
from .oracle import step as oracle_step


def rules_for(fit_pred: str):
    return {
        'take': Rule('take', ('actor', 'item', 'room'),
                     (A('at', ('actor', 'room')), A('at', ('item', 'room'))),
                     (A('has', ('actor', 'item')),),
                     (A('at', ('item', 'room')),)),
        'unlock': Rule('unlock', ('actor', 'item', 'door', 'room'),
                       (A('has', ('actor', 'item')), A('at', ('actor', 'room')),
                        A('near', ('door', 'room')), A(fit_pred, ('item', 'door')),
                        A('locked', ('door',))),
                       (A('unlocked', ('door',)),),
                       (A('locked', ('door',)),)),
        'open': Rule('open', ('actor', 'door', 'room'),
                     (A('at', ('actor', 'room')), A('near', ('door', 'room')),
                      A('unlocked', ('door',))),
                     (A('opened', ('door',)),), ())
    }


def make_world(rng: random.Random, split='train', rooms=None, items=None, doors=None):
    if split == 'train':
        fit_pred = rng.choice(['fits', 'powers', 'matches', 'aligns'])
        item_kind = rng.choice(['key', 'apple', 'tool', 'card'])
    elif split == 'swap':
        fit_pred = rng.choice(['fits', 'powers'])
        item_kind = rng.choice(['apple', 'key'])
    else:
        fit_pred = rng.choice(['harmonizes', 'resonates'])
        item_kind = rng.choice(['crystal', 'seed'])
    # Unrelated, counterfactual relation also present: model must inspect the rule.
    distractor_pred = 'powers' if fit_pred == 'fits' else 'fits'
    counts = (rooms or rng.randint(2, 3), items or rng.randint(2, 4), doors or rng.randint(2, 3))
    n_rooms, n_items, n_doors = counts
    # IDs are randomly generated and NEVER embedded in the neural net.
    tag = hex(rng.getrandbits(36))[2:]
    ids = lambda name, count: [f'{tag}_{name}_{i}' for i in range(count)]
    rs, ks, ds, actors = ids('r', n_rooms), ids('obj', n_items), ids('gate', n_doors), ids('person', 2)
    entities = {**{x: 'room' for x in rs}, **{x: item_kind for x in ks},
                **{x: 'door' for x in ds}, **{x: 'actor' for x in actors}}
    facts = set()
    for actor in actors:
        facts.add(A('at', (actor, rng.choice(rs))))
    for item in ks:
        r = rng.choice(rs)
        if rng.random() < 0.35:
            facts.add(A('has', (rng.choice(actors), item)))
        else:
            facts.add(A('at', (item, r)))
    for door in ds:
        r = rng.choice(rs)
        facts.add(A('near', (door, r)))
        if rng.random() < 0.70:
            facts.add(A('locked', (door,)))
        else:
            facts.add(A('unlocked', (door,)))
        for item in ks:
            if rng.random() < 0.38:
                facts.add(A(fit_pred, (item, door)))
            if rng.random() < 0.38:
                facts.add(A(distractor_pred, (item, door)))
    return World(entities, frozenset(facts), rules_for(fit_pred))


def all_actions(world):
    a = [x for x, kind in world.entities.items() if kind == 'actor']
    items = [x for x, kind in world.entities.items() if kind not in ('actor', 'door', 'room')]
    ds = [x for x, kind in world.entities.items() if kind == 'door']
    rs = [x for x, kind in world.entities.items() if kind == 'room']
    actions = []
    for actor in a:
        for room in rs:
            for item in items:
                actions.append(Action('take', (actor, item, room)))
                for door in ds:
                    actions.append(Action('unlock', (actor, item, door, room)))
            for door in ds:
                actions.append(Action('open', (actor, door, room)))
    return actions


def sample_example(rng: random.Random, split='train'):
    world = make_world(rng, split)
    actions = all_actions(world)
    # Generate approximately balanced valid/invalid examples, for classification.
    positive = []
    negative = []
    for a in actions:
        nxt, ok = oracle_step(world, a)
        (positive if ok else negative).append((a, nxt, ok))
    pool = positive if rng.random() < 0.6 and positive else negative
    action, target, valid = rng.choice(pool or positive)
    return world, action, target, valid


def episode(rng, split='train', length=4):
    world = make_world(rng, split)
    actions = []
    current = world
    for _ in range(length):
        possible = all_actions(current)
        if rng.random() < .65:
            legal = [a for a in possible if oracle_step(current, a)[1]]
        else:
            legal = []
        a = rng.choice(legal or possible)
        actions.append(a)
        current, _ = oracle_step(current, a)
    return world, actions


def canonical_demo():
    entities = {'Anna': 'actor', 'RedKey': 'key', 'Apple': 'apple', 'NorthDoor': 'door', 'Hall': 'room'}
    rules = rules_for('fits')
    facts = frozenset([
        A('at', ('Anna', 'Hall')), A('at', ('RedKey', 'Hall')),
        A('at', ('Apple', 'Hall')), A('near', ('NorthDoor', 'Hall')),
        A('locked', ('NorthDoor',)), A('fits', ('RedKey', 'NorthDoor')),
        A('powers', ('Apple', 'NorthDoor'))])
    world = World(entities, facts, rules)
    seq = [Action('take', ('Anna', 'RedKey', 'Hall')),
           Action('unlock', ('Anna', 'RedKey', 'NorthDoor', 'Hall')),
           Action('open', ('Anna', 'NorthDoor', 'Hall'))]
    return world, seq
