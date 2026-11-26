"""Structured rule format for one explicitly declared free (non-action) variable.

Only syntactic well-formedness is checked here. The semantic conditions are NOT
resolved by validators or the inference pipeline.
"""
from dataclasses import dataclass
from typing import Tuple
from twm.schema import Atom, World, Action


@dataclass(frozen=True)
class RelationalRule:
    action: str
    params: Tuple[str, ...]
    free_var: str
    conditions: Tuple[Atom, ...]
    additions: Tuple[Atom, ...]
    removals: Tuple[Atom, ...]


def validate(world: World, action: Action):
    if action.name not in world.rules:
        raise ValueError('Unknown action')
    rule = world.rules[action.name]
    if not isinstance(rule, RelationalRule):
        raise ValueError('Expected v5.4 relational rule')
    if rule.action != action.name or len(rule.params) != len(action.args):
        raise ValueError('Invalid action signature')
    if len(set(rule.params + (rule.free_var,))) != len(rule.params) + 1:
        raise ValueError('Free variable must differ from action parameters')
    if len(rule.conditions) > 6:
        raise ValueError('Too many clauses for prototype')
    if not rule.additions and not rule.removals:
        raise ValueError('At least one declared effect required')
    if set(rule.additions) & set(rule.removals):
        raise ValueError('Conflicting effect templates')
    allowed = set(rule.params) | {rule.free_var}
    if any(set(atom.args) - allowed for atom in rule.conditions + rule.additions + rule.removals):
        raise ValueError('Undeclared rule variable')
    if not any(rule.free_var in atom.args for atom in rule.additions + rule.removals):
        raise ValueError('Free variable must occur in an effect')
    if not any(rule.free_var in atom.args for atom in rule.conditions):
        raise ValueError('Free variable must occur in a condition')
    if not all(a in world.entities for a in action.args):
        raise ValueError('Unknown action argument')
    if any(any(x not in world.entities for x in f.args) for f in world.facts):
        raise ValueError('Unknown fact argument')
    return rule


def instantiate(atom: Atom, rule: RelationalRule, action: Action, target: str):
    """Pure substitution of an ALREADY NEURALLY SELECTED target; no truth checks."""
    subst = dict(zip(rule.params, action.args))
    subst[rule.free_var] = target
    return Atom(atom.pred, tuple(subst[x] for x in atom.args))
