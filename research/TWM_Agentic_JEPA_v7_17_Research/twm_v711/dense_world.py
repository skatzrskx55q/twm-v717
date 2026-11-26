"""Research-only deterministic action scripts, reference rollouts for training/evaluation.

A script is fixed from its seed and tick: neither the teacher nor the learner
chooses actions. Only the state is rolled forward by the evaluated system.
Facts required by laws are stable; effect facts change as part of the world.
"""
from dataclasses import replace
from random import Random
from twm_v75.world import State, Atom, Gate, Law, AND
from twm_v76.world import Proposal, MultiCase
from twm_v77.world import reference_transition


def dense_template(seed:int, domain='dense', amount=1):
    r=Random(seed)
    es=tuple(f'{domain}/entity/{seed}/{i}' for i in range(6))
    actor=f'{domain}/actor/{seed}'
    capacities=tuple(r.randint(12,16) for _ in es)
    stocks=tuple(r.randint(5,8) for _ in es)
    facts=set()
    # Opposite actions on each of three pairs; additional competing laws use
    # the same objects but have distinct priorities and opposing relation writes.
    pairs=[(0,1),(1,0),(2,3),(3,2),(4,5),(5,4),(0,1),(1,0),(2,3),(3,2)]
    proposals=[]
    for j,(a,b) in enumerate(pairs):
        source=f'{domain}/selector/{j}/source';destination=f'{domain}/selector/{j}/dest';pre=f'{domain}/pre/{j}'
        facts.update(((source,actor,es[a]),(destination,actor,es[b]),(pre,es[a],es[b])))
        expr=Gate(AND,Atom(source,'actor','u'),Gate(AND,Atom(destination,'actor','v'),Atom(pre,'u','v')))
        # Competing add/delete writes on the same keys at indices 6..9.
        effect=f'{domain}/effect/{min(a,b)}'
        law=Law(expr,'transfer',amount,effect,(j%2==0) if j<6 else (j%2==1))
        proposals.append(Proposal(law,priority=j+1,identity=f'{domain}/law/{j}'))
    w=MultiCase(actor,State(es,frozenset(facts),stocks,capacities),tuple(proposals),domain)
    return w


def action_at(template,tick:int,schedule='standard'):
    """Non-adaptive four-proposal action: independent of true or predicted state."""
    # The first three participants reverse their transfers every other tick.
    if schedule not in ('standard','phase','scrambled'):raise ValueError(schedule)
    if schedule=='phase':
        tick=tick+int(template.actor.rsplit('/',1)[-1])%17
    direction=tick%2
    if schedule=='scrambled':
        rng=Random(601*int(template.actor.rsplit('/',1)[-1])+1009*tick)
        ids=tuple(rng.sample(range(10),4))
    elif tick%11==7:
        ids=(direction,2+direction,6+direction,8+direction)
    elif tick%7==5:
        ids=(direction,4+direction,6+direction,8+direction)
    else:
        ids=(direction,2+direction,4+direction,6+direction)
    # Stable per-tick arbitrary priority ordering, known to both rollouts.
    r=Random(1009*(tick+1)+len(template.domain)*31)
    priorities=list(range(1,len(ids)+1));r.shuffle(priorities)
    proposals=tuple(replace(template.proposals[j],priority=priorities[k]) for k,j in enumerate(ids))
    return proposals


def scheduled_world(template,state,tick,schedule='standard'):
    return replace(template,state=state,proposals=action_at(template,tick,schedule))


def teacher_trajectory(seed,length,domain='dense_train',amount=1):
    template=dense_template(seed,domain,amount=amount)
    state=template.state
    worlds=[];edits=0
    for tick in range(length):
        w=scheduled_world(template,state,tick)
        after,yes=reference_transition(w)
        worlds.append(w)
        edits+=int(after!=state)
        state=after
    return worlds,edits
