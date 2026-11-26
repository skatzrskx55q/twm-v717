"""v5.4: match graph evidence to ALL entity pointers by a learned neural matcher.

NO evaluation of rule conditions, combined pattern matching, target selection, or
calls to a reference transition in this runtime. We only expose individual
predicate and argument identity comparisons for each (entity, clause, fact).
After the neural model selects targets, effect-template substitution is syntax,
not an independent decision about the resulting state.

Bounded research prototype: one free variable and explicit effect templates.
"""
from dataclasses import dataclass
import torch
import numpy as np
from twm.schema import Atom, World, Action
from .world import validate, instantiate

F = 10  # predicate same; arity same; four arg matches; four observed slots


@dataclass
class Query:
    features: torch.Tensor     # [N,K,S,10]
    fact_mask: torch.Tensor    # [S]
    clause_mask: torch.Tensor  # [K]
    entity_mask: torch.Tensor  # [N]
    entities: tuple


def encode(world: World, action: Action, *, max_entities=32, max_facts=96):
    rule = validate(world, action)
    entities = tuple(sorted(world.entities))
    facts = tuple(sorted(world.facts))
    if len(entities) > max_entities or len(facts) > max_facts:
        raise ValueError('World exceeds v5.4 bounded pointer capacity')
    # Numeric IDs are used ONLY to compute independent equality flags. No
    # behavior is learned from an entity's number; relabelling is equivariant.
    n, ksize, ssize = len(entities), max(1, len(rule.conditions)), max(1, len(facts))
    arr = np.zeros((n, ksize, ssize, F), dtype=np.float32)
    index = {entity: i for i, entity in enumerate(entities)}
    fact_args = np.full((ssize, 4), -1, dtype=np.int32)
    for j, fact in enumerate(facts):
        fact_args[j, :len(fact.args)] = [index[a] for a in fact.args]
    action_subst = dict(zip(rule.params, action.args))
    for k, clause in enumerate(rule.conditions):
        arr[:, k, :, 0] = np.array([float(clause.pred == f.pred) for f in facts],
                                  dtype=np.float32)[None, :]
        arr[:, k, :, 1] = np.array([float(len(clause.args) == len(f.args)) for f in facts],
                                  dtype=np.float32)[None, :]
        clause_args = np.full((n,4), -2, dtype=np.int32)
        for i, entity in enumerate(entities):
            binding = dict(action_subst)
            binding[rule.free_var] = entity
            clause_args[i, :len(clause.args)] = [index[binding[a]] for a in clause.args]
        matches = clause_args[:, None, :] == fact_args[None, :, :]
        arr[:, k, :, 2:6] = matches.astype(np.float32)
        arr[:, k, :, 6:6+len(clause.args)] = 1.
    fea = torch.from_numpy(arr)
    return Query(fea, torch.ones(len(facts) or 1, dtype=torch.bool) if facts else
                 torch.zeros(1, dtype=torch.bool),
                 torch.ones(len(rule.conditions) or 1, dtype=torch.bool) if rule.conditions else
                 torch.zeros(1, dtype=torch.bool),
                 torch.ones(len(entities), dtype=torch.bool), entities)


def collate(queries, device='cpu'):
    if not queries:
        raise ValueError('Empty batch')
    b = len(queries)
    n = max(len(q.entities) for q in queries)
    k = max(q.features.shape[1] for q in queries)
    s = max(q.features.shape[2] for q in queries)
    x = torch.zeros((b, n, k, s, F), device=device)
    em = torch.zeros((b, n), dtype=torch.bool, device=device)
    cm = torch.zeros((b, k), dtype=torch.bool, device=device)
    fm = torch.zeros((b, s), dtype=torch.bool, device=device)
    for i, q in enumerate(queries):
        nn, kk, ss = q.features.shape[:3]
        x[i, :nn, :kk, :ss] = q.features.to(device)
        em[i, :nn] = q.entity_mask.to(device)
        cm[i, :kk] = q.clause_mask.to(device)
        fm[i, :ss] = q.fact_mask.to(device)
    return x, fm, cm, em


@torch.no_grad()
def predict(model, world: World, action: Action, threshold=.5):
    q = encode(world, action)
    device = next(model.parameters()).device
    scores = model(*collate([q], device)).sigmoid()[0, :len(q.entities)]
    selected = [entity for entity, score in zip(q.entities, scores) if score.item() >= threshold]
    rule = validate(world, action)
    facts = set(world.facts)
    edits = []
    for target in selected:
        for clause in rule.removals:
            atom = instantiate(clause, rule, action, target)
            if atom in facts:
                facts.remove(atom)
                edits.append(('remove', atom))
        for clause in rule.additions:
            atom = instantiate(clause, rule, action, target)
            if atom not in facts:
                facts.add(atom)
                edits.append(('add', atom))
    return world.with_facts(facts), {'selected': tuple(selected),
                                      'scores': dict(zip(q.entities, scores.tolist())),
                                      'edits': tuple(edits),
                                      'entities_examined': len(q.entities)}


@torch.no_grad()
def rollout(model, world, actions):
    states = []
    for action in actions:
        world, _ = predict(model, world, action)
        states.append(world)
    return states
