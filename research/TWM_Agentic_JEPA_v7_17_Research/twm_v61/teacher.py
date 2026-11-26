"""Reference teacher ONLY for training labels and evaluation.

DO NOT import in twm_v61/inference.py or model.py. Inference errors are NOT
repaired using this oracle.
"""
from dataclasses import replace
from .world import NumericWorld,NumericAction,NumericLaw,validate

def transition(world:NumericWorld,action:NumericAction,law:NumericLaw):
    validate(world,action,law)
    src,dst,actor=action.source,action.destination,action.actor
    a=action.amount
    permitted = (not law.require_owner or (actor,src) in world.owns)
    permitted &= (not law.require_link or (src,dst) in world.links)
    permitted &= (not law.require_near or (actor,dst) in world.nearby)
    if action.op in ('transfer','consume'):
        permitted &= world.stocks[src]>=a
    if action.op in ('transfer','produce'):
        permitted &= world.stocks[dst]+a<=world.capacities[dst]
    if not permitted: return world,False
    v=list(world.stocks)
    if action.op in ('transfer','consume'): v[src]-=a
    if action.op in ('transfer','produce'): v[dst]+=a
    return replace(world,stocks=tuple(v)),True
