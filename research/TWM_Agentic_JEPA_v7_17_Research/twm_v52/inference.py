"""INFERENCE ONLY: syntax grounding + neural choice of *every* state edit.

The only symbolic operations here are validation, argument substitution, and
membership lookup in the *given* facts. In particular this module never
computes conjunction satisfaction, chooses whether effects fire, or imports
an oracle. This is a deliberately narrow **grounded** prototype: the named
rule itself supplies candidate effect addresses, per `twm.schema`. Future
work must remove that crutch to satisfy the full manifesto.
"""
from dataclasses import dataclass
from typing import Tuple

import torch
from twm.schema import World, Action, Atom, validate_world, bind_pattern, candidate_atoms


@dataclass(frozen=True)
class Query:
    conditions: torch.Tensor   # [K, 2] = condition-present / atom-is-in-world
    condition_mask: torch.Tensor
    candidates: torch.Tensor   # [C, 3] = fact-present / declared-add / declared-remove
    candidate_mask: torch.Tensor
    atoms: Tuple[Atom, ...]


def encode_query(world: World, action: Action) -> Query:
    """Factual feature lookup only; no precondition aggregation or physics.

    Predicate and object names may be arbitrary and are never assigned a
    learned ordinal. Only current rule variables may be bound by an action.
    """
    validate_world(world, action)
    rule = world.rules.get(action.name)
    if rule is not None and len(rule.params) != len(action.args):
        raise ValueError('Action arity does not match declared rule')
    atoms = candidate_atoms(world, action)
    candidate_features = []
    clauses = []
    if rule is not None:
        add = frozenset(bind_pattern(e, rule, action) for e in rule.additions)
        remove = frozenset(bind_pattern(e, rule, action) for e in rule.removals)
        if add & remove:
            raise ValueError('Conflicting declared edits are outside v5.2 benchmark')
        for condition in rule.conditions:
            ground = bind_pattern(condition, rule, action)
            clauses.append((1., float(ground in world.facts)))
    else:
        add = remove = frozenset()
    for atom in atoms:
        candidate_features.append((float(atom in world.facts),
                                   float(atom in add), float(atom in remove)))
    # A one-element padded tensor is used only when the lists are empty.
    cond = torch.tensor(clauses or [(0., 0.)], dtype=torch.float32)
    cond_mask = torch.tensor([True] * len(clauses) or [False], dtype=torch.bool)
    cand = torch.tensor(candidate_features or [(0., 0., 0.)], dtype=torch.float32)
    cand_mask = torch.tensor([True] * len(atoms) or [False], dtype=torch.bool)
    return Query(cond, cond_mask, cand, cand_mask, atoms)


def collate(queries, device='cpu'):
    batch = len(queries)
    if not batch:
        raise ValueError('Empty batch')
    max_conditions = max(q.conditions.shape[0] for q in queries)
    max_atoms = max(q.candidates.shape[0] for q in queries)
    conditions = torch.zeros(batch, max_conditions, 2, device=device)
    cond_mask = torch.zeros(batch, max_conditions, dtype=torch.bool, device=device)
    candidates = torch.zeros(batch, max_atoms, 3, device=device)
    candidate_mask = torch.zeros(batch, max_atoms, dtype=torch.bool, device=device)
    for i, q in enumerate(queries):
        nc, na = len(q.conditions), len(q.candidates)
        conditions[i, :nc] = q.conditions.to(device)
        cond_mask[i, :nc] = q.condition_mask.to(device)
        candidates[i, :na] = q.candidates.to(device)
        candidate_mask[i, :na] = q.candidate_mask.to(device)
    return conditions, cond_mask, candidates, candidate_mask


@torch.no_grad()
def predict(model, world: World, action: Action, threshold=.5):
    """Predicts an autonomous next world. No teacher state is consulted."""
    query = encode_query(world, action)
    inputs = collate([query], device=next(model.parameters()).device)
    probs = model.probabilities(*inputs)[0]
    # Only model logits decide whether to apply an edit to each candidate.
    facts = set(world.facts)
    edits = {}
    for atom, probability in zip(query.atoms, probs[:len(query.atoms)].tolist()):
        if probability >= threshold:
            if atom in facts:
                facts.remove(atom)
                edits[atom] = 'remove'
            else:
                facts.add(atom)
                edits[atom] = 'add'
    return world.with_facts(facts), {'edits': edits, 'scores': dict(zip(query.atoms, probs[:len(query.atoms)].tolist()))}


@torch.no_grad()
def rollout(model, world: World, actions, threshold=.5):
    """True autoregression: only the model's prior output is used."""
    states = []
    current = world
    for action in actions:
        current, _ = predict(model, current, action, threshold=threshold)
        states.append(current)
    return states
