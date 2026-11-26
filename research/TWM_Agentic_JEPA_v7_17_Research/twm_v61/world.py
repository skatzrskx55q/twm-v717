"""v6.1: typed quantitative facts and explicit rule flags.

World state contains integer resources, capacity, and binary relations. At
inference, representation extraction only reads facts; it does not check
preconditions, compute effects, or call the reference teacher.
"""
from dataclasses import dataclass, replace
from typing import Tuple, FrozenSet
import numpy as np

MAX_STOCK = 12
MAX_AMOUNT = 6
OPS = ('transfer', 'consume', 'produce')
DELTA_VALUES = np.arange(-MAX_AMOUNT, MAX_AMOUNT+1, dtype=np.int64)

@dataclass(frozen=True)
class NumericWorld:
    stocks: Tuple[int, ...]
    capacities: Tuple[int, ...]
    owns: FrozenSet[Tuple[int, int]]
    links: FrozenSet[Tuple[int, int]]
    nearby: FrozenSet[Tuple[int, int]]
    # Optional arbitrary object names are display identifiers, not model inputs.
    names: Tuple[str, ...] = ()

@dataclass(frozen=True)
class NumericAction:
    actor: int
    source: int
    destination: int
    amount: int
    op: str

@dataclass(frozen=True)
class NumericLaw:
    require_owner: bool
    require_link: bool
    require_near: bool


def validate(world: NumericWorld, action: NumericAction, law: NumericLaw):
    n = len(world.stocks)
    if len(world.capacities)!=n or not (3<=n<=128):
        raise ValueError('Invalid object count or capacity shape')
    if world.names and len(world.names)!=n:
        raise ValueError('Invalid names')
    if any(not isinstance(x,int) or x<0 or x>MAX_STOCK for x in world.stocks):
        raise ValueError('Invalid stock')
    if any(not isinstance(x,int) or x<1 or x>MAX_STOCK for x in world.capacities):
        raise ValueError('Invalid capacity')
    if any(s>c for s,c in zip(world.stocks,world.capacities)):
        raise ValueError('Stock exceeds capacity')
    if (action.op not in OPS or not 1<=action.amount<=MAX_AMOUNT or
        len({action.actor,action.source,action.destination})!=3 or
        any(not 0<=v<n for v in (action.actor,action.source,action.destination))):
        raise ValueError('Invalid action')
    for relations in (world.owns,world.links,world.nearby):
        if any(not (0<=a<n and 0<=b<n) for a,b in relations):
            raise ValueError('Invalid relation')


def read_features(world: NumericWorld, action: NumericAction, law: NumericLaw) -> np.ndarray:
    """Read role indices and raw observed binary facts; NO validity/effect oracle.

    Only equalities, array indexing and normalization are used. In particular,
    no 'is_legal', 'can_transfer', action-delta, sufficient-stock or headroom-
    comparison flags are passed to the net.
    """
    validate(world,action,law)
    n=len(world.stocks)
    x=np.zeros((n,23),dtype=np.float32)
    src=action.source; dst=action.destination; actor=action.actor
    for i in range(n):
        x[i,0]=world.stocks[i]/MAX_STOCK
        x[i,1]=world.capacities[i]/MAX_STOCK
        x[i,2]=world.stocks[src]/MAX_STOCK
        x[i,3]=world.capacities[src]/MAX_STOCK
        x[i,4]=world.stocks[dst]/MAX_STOCK
        x[i,5]=world.capacities[dst]/MAX_STOCK
        x[i,6]=action.amount/MAX_AMOUNT
        x[i,7]=float(i==src)
        x[i,8]=float(i==dst)
        x[i,9]=float(i==actor)
        x[i,10]=float((actor,src) in world.owns)
        x[i,11]=float((src,dst) in world.links)
        x[i,12]=float((actor,dst) in world.nearby)
        x[i,13]=float(law.require_owner)
        x[i,14]=float(law.require_link)
        x[i,15]=float(law.require_near)
        x[i,16+OPS.index(action.op)]=1.
        x[i,19]=float((src,actor) in world.owns)
        x[i,20]=float((dst,src) in world.links)
        x[i,21]=float((dst,actor) in world.nearby)
        x[i,22]=1.
    return x


def permute(world,action,permutation):
    """Permute index assignments, consistently updating all references."""
    n=len(world.stocks)
    if sorted(permutation)!=list(range(n)): raise ValueError('Not a permutation')
    inv={old:new for new,old in enumerate(permutation)}
    def remap(edges): return frozenset((inv[a], inv[b]) for a,b in edges)
    new_world=NumericWorld(tuple(world.stocks[i] for i in permutation),
                           tuple(world.capacities[i] for i in permutation),
                           remap(world.owns),remap(world.links),remap(world.nearby),
                           tuple(world.names[i] for i in permutation) if world.names else ())
    new_action=replace(action,actor=inv[action.actor],source=inv[action.source],destination=inv[action.destination])
    return new_world,new_action
