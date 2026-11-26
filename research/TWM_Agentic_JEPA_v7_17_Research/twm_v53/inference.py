"""v5.3 predictor: exhaustive action-local predicate/tuple universe + neural edits.

No candidate comes from grounding effects. Neither condition conjunction nor effect
predicate/tuple conjunction is computed symbolically. Atomic comparisons are
represented as separate features for a learned neural matcher. Grounding of
individual conditions is syntactic infrastructure, not a transition executor.

Limit: novel facts are generated only for argument tuples drawn from action.args.
Existing facts for any other entities are always retained as candidates. The
signature vocabulary is read from observed facts and declared rule patterns;
this is not open-vocabulary natural-language comprehension.
"""
from dataclasses import dataclass
from itertools import product
from typing import Tuple
import torch
from twm.schema import Atom, World, Action, validate_world, bind_pattern

MAX_ARITY = 4
EFFECT_FEATURES = 12


@dataclass(frozen=True)
class Query:
    conditions: torch.Tensor      # [K, 2]: individual ground premise truth (no AND)
    condition_mask: torch.Tensor  # [K]
    candidates: torch.Tensor      # [C, 2]: present / arity fraction
    candidate_mask: torch.Tensor  # [C]
    effects: torch.Tensor         # [C, E, 12]: atomic structural comparisons
    effect_mask: torch.Tensor     # [E]
    atoms: Tuple[Atom, ...]


def structural_universe(world: World, action: Action, *, max_atoms=4096):
    """Enumerate all declared predicate signatures over action participants.

    Important: NO `candidate_atoms`, NO `bind_pattern` for effects and NO
    retrieval of effect-derived ground target addresses. All signatures use
    an action-relative Cartesian product, independent of effect *positions*.
    The rule may supply predicate signatures; it does not supply candidates.
    """
    rule = world.rules.get(action.name)
    signatures = {(atom.pred, len(atom.args)) for atom in world.facts}
    if rule is not None:
        signatures.update((atom.pred, len(atom.args))
                          for atom in rule.conditions + rule.additions + rule.removals)
    generated = set(world.facts)
    for pred, arity in sorted(signatures):
        if arity > MAX_ARITY:
            raise ValueError('Relation arity exceeds prototype limit')
        for args in product(action.args, repeat=arity):
            generated.add(Atom(pred, args))
            if len(generated) > max_atoms:
                raise ValueError(f'Candidate universe exceeds {max_atoms}; use a smaller world')
    return tuple(sorted(generated))


def encode_query(world: World, action: Action) -> Query:
    validate_world(world, action)
    rule = world.rules.get(action.name)
    if rule and len(rule.params) != len(action.args):
        raise ValueError('Wrong action argument count')
    atoms = structural_universe(world, action)
    conditions = []
    if rule:
        for clause in rule.conditions:
            ground = bind_pattern(clause, rule, action)
            conditions.append([1., float(ground in world.facts)])
    effect_templates = (([(e, 1., 0.) for e in rule.additions] +
                         [(e, 0., 1.) for e in rule.removals]) if rule else [])
    if rule and set(rule.additions) & set(rule.removals):
        raise ValueError('Conflicting identical effect templates')
    candidates = [[float(atom in world.facts), len(atom.args) / MAX_ARITY] for atom in atoms]
    # Every element of an effect's identity is compared separately. There is NO
    # AND / all / complete pattern match. A neural net must compose matches.
    effect_features = []
    arg_binding = dict(zip(rule.params, action.args)) if rule else {}
    for candidate in atoms:
        per_candidate = []
        for template, is_add, is_remove in effect_templates:
            same_pred = float(candidate.pred == template.pred)
            same_arity = float(len(candidate.args) == len(template.args))
            matches = [0.] * MAX_ARITY
            observed = [0.] * MAX_ARITY
            for j in range(min(len(candidate.args), len(template.args), MAX_ARITY)):
                observed[j] = 1.
                matches[j] = float(candidate.args[j] == arg_binding[template.args[j]])
            per_candidate.append([same_pred, same_arity, *matches, *observed,
                                  is_add, is_remove])
        effect_features.append(per_candidate if per_candidate else [[0.] * EFFECT_FEATURES])
    cond_t = torch.tensor(conditions or [[0., 0.]], dtype=torch.float32)
    candidate_t = torch.tensor(candidates or [[0., 0.]], dtype=torch.float32)
    effect_t = torch.tensor(effect_features or [[[0.] * EFFECT_FEATURES]], dtype=torch.float32)
    return Query(cond_t, torch.tensor([True] * len(conditions) or [False]),
                 candidate_t, torch.tensor([True] * len(atoms) or [False]),
                 effect_t, torch.tensor([True] * len(effect_templates) or [False]), atoms)


def collate(queries, device='cpu'):
    if not queries:
        raise ValueError('Empty input')
    batch = len(queries)
    max_k = max(len(q.conditions) for q in queries)
    max_c = max(len(q.candidates) for q in queries)
    max_e = max(len(q.effect_mask) for q in queries)
    c = torch.zeros((batch, max_k, 2), device=device)
    cm = torch.zeros((batch, max_k), dtype=torch.bool, device=device)
    a = torch.zeros((batch, max_c, 2), device=device)
    am = torch.zeros((batch, max_c), dtype=torch.bool, device=device)
    e = torch.zeros((batch, max_c, max_e, EFFECT_FEATURES), device=device)
    em = torch.zeros((batch, max_e), dtype=torch.bool, device=device)
    for i, q in enumerate(queries):
        nk, nc, ne = len(q.conditions), len(q.candidates), len(q.effect_mask)
        c[i, :nk] = q.conditions.to(device)
        cm[i, :nk] = q.condition_mask.to(device)
        a[i, :nc] = q.candidates.to(device)
        am[i, :nc] = q.candidate_mask.to(device)
        e[i, :nc, :ne] = q.effects.to(device)
        em[i, :ne] = q.effect_mask.to(device)
    return c, cm, a, am, e, em


@torch.no_grad()
def predict(model, world: World, action: Action):
    query = encode_query(world, action)
    probs = model.probabilities(*collate([query], next(model.parameters()).device))[0, :len(query.atoms)]
    classes = probs.argmax(dim=-1).tolist()  # 0 preserve / 1 add / 2 remove
    facts = set(world.facts)
    edits = {}
    for atom, choice in zip(query.atoms, classes):
        if choice == 1 and atom not in facts:
            facts.add(atom)
            edits[atom] = 'add'
        elif choice == 2 and atom in facts:
            facts.remove(atom)
            edits[atom] = 'remove'
    return world.with_facts(facts), {'edits': edits, 'scores': {atom: tuple(p.tolist()) for atom, p in zip(query.atoms, probs)},
                                     'candidates_examined': len(query.atoms)}


@torch.no_grad()
def rollout(model, world: World, actions):
    states = []
    current = world
    for action in actions:
        current, _ = predict(model, current, action)
        states.append(current)
    return states
