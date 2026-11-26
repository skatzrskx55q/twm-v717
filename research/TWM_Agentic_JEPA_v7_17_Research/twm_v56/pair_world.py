"""Two independent free-variable rules: representation/validation only.

No semantic condition evaluation or effect instantiation in this module.
"""
from dataclasses import dataclass
from twm.schema import Atom, World, Action

@dataclass(frozen=True)
class PairRule:
    action: str
    params: tuple[str,...]
    free_vars: tuple[str,str]
    conditions: tuple[Atom,...]
    additions: tuple[Atom,...]
    removals: tuple[Atom,...]


def validate_pair(world:World,action:Action):
    rule=world.rules.get(action.name)
    if not isinstance(rule,PairRule):
        raise ValueError('Expected PairRule')
    if rule.action!=action.name or len(rule.params)!=len(action.args):
        raise ValueError('Invalid action')
    if len(set(rule.params+rule.free_vars))!=len(rule.params)+2:
        raise ValueError('Rule variables must be distinct')
    if not (1<=len(rule.conditions)<=6) or not (rule.additions or rule.removals):
        raise ValueError('Unsupported clauses/effects')
    if set(rule.additions)&set(rule.removals):
        raise ValueError('Identical effect templates')
    allowed=set(rule.params+rule.free_vars)
    for template in rule.conditions+rule.additions+rule.removals:
        if set(template.args)-allowed:
            raise ValueError('Undeclared variable')
    for free in rule.free_vars:
        if not any(free in c.args for c in rule.conditions):
            raise ValueError('Unconstrained free variable')
    if not any(any(free in e.args for free in rule.free_vars)
               for e in rule.additions+rule.removals):
        raise ValueError('No effect with free variables')
    if any(a not in world.entities for a in action.args):
        raise ValueError('Unknown action participant')
    if any(a not in world.entities for f in world.facts for a in f.args):
        raise ValueError('Unknown entity in fact')
    return rule
