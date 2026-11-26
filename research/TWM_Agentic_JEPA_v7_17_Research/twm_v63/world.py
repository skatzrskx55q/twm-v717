"""Explicit typed representation; no semantic precondition/effect evaluator.

The v6.3 lab domain is intentionally narrow: three numeric operations and four
relation-effect policies. This is NOT arbitrary user-defined world logic.
"""
from dataclasses import dataclass
from twm_v61.world import NumericWorld, NumericAction, NumericLaw, validate

REL_MODES=('none','move_owner','reverse_link','move_near')
PREDICATES=('owns','links','nearby')

@dataclass(frozen=True)
class JointLaw:
    numeric: NumericLaw
    relation_mode: str


def check(world:NumericWorld, action:NumericAction, law:JointLaw):
    validate(world,action,law.numeric)
    if law.relation_mode not in REL_MODES:
        raise ValueError('Unknown relation-effect mode')


def relation_set(world,predicate):
    return getattr(world,predicate)
