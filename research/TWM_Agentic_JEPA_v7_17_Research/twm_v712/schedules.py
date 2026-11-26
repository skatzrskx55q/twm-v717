"""Deterministic teacher-independent proposals; evaluation also uses withheld schedules.

We never adapt action choice to true/predicted state. An arbitrary action can be
inactive, and the evaluator reports its *measured* teacher change density.
"""
from dataclasses import replace
from random import Random
from twm_v711.dense_world import scheduled_world as old_scheduled_world

TRAIN_SCHEDULES=('standard','phase','scrambled','crossmix')
TEST_ONLY_SCHEDULES=('blockmix','alternate','scrambled_ood')

def action_at(template,tick,schedule):
    if schedule in ('standard','phase','scrambled'):
        return old_scheduled_world(template,template.state,tick,schedule).proposals
    seed=int(template.actor.rsplit('/',1)[-1]);n=len(template.proposals)
    if schedule=='crossmix':
        # Two counterbalancing transfer laws plus two conflict candidates.
        rng=Random(3709*seed+6113*tick+103)
        direction=(tick+seed%2)%2
        ids=(direction,rng.choice((2,3,4,5)),rng.choice((6,7)),rng.choice((8,9)))
    elif schedule=='blockmix':
        # Held out: consecutive high-interference bursts, long phase changes.
        rng=Random(seed*293+tick*1033+1709)
        block=(tick//5+seed%3)%3
        pairs=((0,1,6,7),(2,3,8,9),(4,5,6,9))[block]
        ids=tuple(rng.sample(pairs,4))
    elif schedule=='alternate':
        # Held out: alternates disjoint and jointly conflicting groups.
        rng=Random(seed*571+tick*1889+701)
        ids=(0,2,4,6) if (tick//3)%2==0 else (1,3,5,9)
        ids=tuple(ids[(j+seed)%4] for j in range(4))
    elif schedule=='scrambled_ood':
        rng=Random(seed*4999+tick*7331+421)
        ids=tuple(rng.sample(range(n),4))
    else:raise ValueError(schedule)
    # Shuffle both presentation order and declared priority, no physics used.
    order=list(range(4));rng.shuffle(order)
    p=list(range(1,5));rng.shuffle(p)
    return tuple(replace(template.proposals[ids[order[j]]],priority=p[j]) for j in range(4))

def scheduled_world(template,state,tick,schedule):
    return replace(template,state=state,proposals=action_at(template,tick,schedule))
