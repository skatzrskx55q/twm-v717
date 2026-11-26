"""Synthetic generator for training/evaluation only (oracle never used in inference).

Offers 1..10 *true* effects, even when the ranker has seen fewer at training.
All observed worlds have empty rule tables to prevent target leakage.
"""
from __future__ import annotations
from dataclasses import dataclass
import random
from twm.schema import Atom, Action, Rule, World
from twm.oracle import step
from twm_v34.induce import Observation, VARIABLES

@dataclass
class Episode:
    observations: list[Observation]
    truth: Rule
    held_out: list[tuple[World, Action, World, bool]]


def generate(seed: int, effect_count: int = 2, force_arity: int | None = None,
             challenge: bool = True, correlated_noise: bool = False,
             n_success: int = 4, n_failure: int = 3, n_controls: int = 3,
             n_conditions: int = 2):
    if not 1 <= effect_count <= 10 or not 1 <= n_conditions <= 6:
        raise ValueError('effects 1..10 and conditions 1..6 required')
    rng = random.Random(seed)
    n = force_arity or (4 if challenge and seed % 3 == 0 else rng.choice((2, 3)))
    params = VARIABLES[:n]
    prefix = f'w35_{seed}_'
    conditions = tuple(Atom(f'{prefix}guard{j}', (params[j % n], params[(j + 1) % n]))
                       for j in range(n_conditions))
    adds, rems = [], []
    for j in range(effect_count):
        # Each effect is a novel predicate; different arities, role bindings and signs.
        args = (params[j % n],) if j % 2 else (params[j % n], params[(j + 1) % n])
        atom = Atom(f'{prefix}effect{j}', args)
        (rems if j % 3 == 1 else adds).append(atom)
    rule = Rule(prefix + 'act', params, conditions, tuple(adds), tuple(rems))

    def public(world):
        return World(dict(world.entities), frozenset(world.facts), {})

    def generate_one(k, mode):
        names = tuple(f'{prefix}{mode}{k}_actor{j}' for j in range(n))
        extra = f'{prefix}{mode}{k}_bystander'
        mapping = dict(zip(params, names))
        def ground(a):
            return Atom(a.pred, tuple(mapping[x] for x in a.args))
        pre = {ground(a) for a in conditions + tuple(rems)}
        if mode == 'failure':
            pre.remove(ground(conditions[k % len(conditions)]))
        for i in range(5):
            if rng.random() < .45:
                pre.add(Atom(f'{prefix}background{i}', (names[i % n],)))
        before = World({x: 'part' for x in (*names, extra)}, frozenset(pre), {rule.action: rule})
        action = Action(rule.action, names)
        if mode == 'control':
            after = before.copy()
            attempted = False
            succeeded = None
        else:
            after, succeeded = step(before, action)
            attempted = True
        post = set(after.facts)
        if rng.random() < .32:
            post.add(Atom(f'{prefix}ambient', (names[0],)))
        if rng.random() < .24:
            post.add(Atom(f'{prefix}wind{k % 3}', (names[-1],)))
        if correlated_noise and mode == 'success' and rng.random() < .83:
            post.add(Atom(f'{prefix}confounder', (names[-1],)))
        if rng.random() < .2:
            post.add(Atom(f'{prefix}unrelated', (extra,)))
        return (Observation(public(before), action, public(before.with_facts(post)),
                            attempted, succeeded),
                public(before), action, public(after), succeeded)

    observations = ([generate_one(k, 'success')[0] for k in range(n_success)] +
                    [generate_one(k, 'failure')[0] for k in range(n_failure)] +
                    [generate_one(k, 'control')[0] for k in range(n_controls)])
    held = [generate_one(1000+k, 'success' if k % 2 == 0 else 'failure')[1:]
            for k in range(4)]
    rng.shuffle(observations)
    return Episode(observations, rule, held)
