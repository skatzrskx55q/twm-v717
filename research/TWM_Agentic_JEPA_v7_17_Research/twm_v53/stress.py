"""Independent stress distribution; not imported by predictor or training loop.

The v5.2 generator uses 3 action arguments and up to binary premises/effects.
This suite adds unseen arity 3/4, varied argument orders, 4 actors, new
predicates, same predicate with multiple instantiations, distractors.
"""
import random
from twm.schema import World, Rule, Action, Atom, bind_pattern
from twm_v52.training_data import external_next
from .inference import predict, rollout


def unseen_grammar(seed, *, max_arity=4, variable_count=4, force=None):
    rng = random.Random(seed)
    roles = tuple(f'role_{i}' for i in range(variable_count))
    ids = [f'object_{seed}_{i*17+3}' for i in range(variable_count + 4)]
    action = Action('fabricate', tuple(ids[:variable_count]))
    entities = {x: f'type_{i%4}' for i, x in enumerate(ids)}
    predicate_base = f'unseen_{seed%7}'
    # No fixed predicate names/variable order, larger arities than train.
    pool = []
    for i in range(7):
        arity = rng.randint(1, max_arity)
        chosen = tuple(rng.choice(roles) for _ in range(arity))
        pool.append(Atom(f'{predicate_base}_p{i}', chosen))
    conditions = tuple(pool[:rng.randint(1, 4)])
    effects = tuple(pool[4:4 + rng.randint(1, 3)])
    add, rem = [], []
    for atom in effects:
        (add if rng.random() < .5 else rem).append(atom)
    rule = Rule(action.name, roles, conditions, tuple(add), tuple(rem))
    facts = set()
    missing = rng.choice(conditions) if force is False else None
    for atom in pool:
        present = atom in conditions if force is True else (rng.random() < .65)
        if atom == missing:
            present = False
        if atom in effects and force is True:
            present = atom in rem
        if present:
            facts.add(bind_pattern(atom, rule, action))
        # Same relation, other instances: false-positive traps.
        for _ in range(2):
            args = tuple(rng.choice(ids) for _ in atom.args)
            facts.add(Atom(atom.pred, args))
    return World(entities, frozenset(facts), {action.name: rule}), action


def assess(model, count=100, seed=7_000_000, *, max_arity=4, variable_count=4):
    exact = edits_exact = noops_exact = total_edits = total_noops = 0
    tp = fp = fn = 0
    n_candidates = []
    for s in range(seed, seed + count):
        w, a = unseen_grammar(s, max_arity=max_arity, variable_count=variable_count)
        expected = external_next(w, a)
        guess, trace = predict(model, w, a)
        n_candidates.append(trace['candidates_examined'])
        good = guess.facts == expected.facts
        exact += good
        if expected.facts == w.facts:
            total_noops += 1
            noops_exact += good
        else:
            total_edits += 1
            edits_exact += good
        truth = w.facts ^ expected.facts
        predicted = w.facts ^ guess.facts
        tp += len(truth & predicted)
        fp += len(predicted - truth)
        fn += len(truth - predicted)
    return {'exact':exact, 'total':count, 'changes_exact':f'{edits_exact}/{total_edits}',
            'noop_exact':f'{noops_exact}/{total_noops}',
            'tp':tp,'fp':fp,'fn':fn,'candidates_avg':round(sum(n_candidates)/count,1),
            'candidates_max':max(n_candidates), 'max_arity':max_arity,
            'variable_count':variable_count}
