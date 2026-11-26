"""TWM symbolic data contract (representation only; the neural model does NOT call the oracle)."""
from dataclasses import dataclass, field
from typing import Dict, Tuple, FrozenSet, Sequence


@dataclass(frozen=True, order=True)
class Atom:
    pred: str
    args: Tuple[str, ...]

    def __post_init__(self):
        if len(self.args) > 4:
            raise ValueError('Prototype supports relation arity 0..4; extend MAX_ARITY for more')


@dataclass(frozen=True)
class Rule:
    action: str
    params: Tuple[str, ...]
    conditions: Tuple[Atom, ...]
    additions: Tuple[Atom, ...]
    removals: Tuple[Atom, ...]


@dataclass(frozen=True)
class Action:
    name: str
    args: Tuple[str, ...]


@dataclass
class World:
    entities: Dict[str, str]
    facts: FrozenSet[Atom]
    rules: Dict[str, Rule]

    def copy(self):
        return World(dict(self.entities), frozenset(self.facts), dict(self.rules))

    def with_facts(self, facts):
        return World(dict(self.entities), frozenset(facts), dict(self.rules))


def bind_pattern(pattern: Atom, rule: Rule, action: Action) -> Atom:
    """Syntactic grounding ONLY. Never checks whether the pattern is satisfied."""
    if action.name != rule.action or len(action.args) != len(rule.params):
        raise ValueError('Action does not match rule signature')
    bindings = dict(zip(rule.params, action.args))
    return Atom(pattern.pred, tuple(bindings.get(x, x) for x in pattern.args))


def candidate_atoms(world: World, action: Action) -> Tuple[Atom, ...]:
    """Enumerate existing facts and syntactically possible effects; no rules evaluated.

    NOTICE: Candidate retrieval from stated rule effects is an explicit prototype
    limitation. The NEURAL predictor alone chooses which candidates to change.
    """
    facts = set(world.facts)
    rule = world.rules.get(action.name)
    if rule is not None and len(rule.params) == len(action.args):
        for effect in rule.additions + rule.removals:
            facts.add(bind_pattern(effect, rule, action))
    return tuple(sorted(facts))


def validate_world(world: World, action: Action = None):
    for fact in world.facts:
        for obj in fact.args:
            if obj not in world.entities:
                raise ValueError(f'Missing entity {obj} in fact {fact}')
    if action is not None:
        for obj in action.args:
            if obj not in world.entities:
                raise ValueError(f'Missing entity {obj} in action {action}')
    for rule in world.rules.values():
        for atom in rule.conditions + rule.additions + rule.removals:
            for var in atom.args:
                if var not in rule.params:
                    raise ValueError(f'Undeclared rule variable: {var}')
    return True


def world_string(world: World):
    return '\n'.join([f'Объекты: {world.entities}', 'Факты:'] +
                     ['  ' + f'{x.pred}({", ".join(x.args)})' for x in sorted(world.facts)])
