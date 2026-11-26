"""Reference oracle: training/evaluation ONLY. NEVER imported by inference/model.

Effects have set semantics. The oracle decides whether the action is permitted;
no oracle-based repairs are performed after neural predictions.
"""
from dataclasses import replace
from twm_v61.teacher import transition
from .world import check


def reference_next(world,action,law):
    check(world,action,law)
    next_world,accepted=transition(world,action,law.numeric)
    if not accepted:return world,False
    a,s,d=action.actor,action.source,action.destination
    owns=set(world.owns); links=set(world.links); near=set(world.nearby)
    if law.relation_mode=='move_owner':
        owns.discard((a,s)); owns.add((a,d))
    elif law.relation_mode=='reverse_link':
        links.discard((s,d)); links.add((d,s))
    elif law.relation_mode=='move_near':
        near.discard((a,s)); near.add((a,d))
    return replace(next_world,owns=frozenset(owns),links=frozenset(links),nearby=frozenset(near)),True
