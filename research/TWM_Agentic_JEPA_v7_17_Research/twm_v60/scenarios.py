"""Fresh evaluation worlds. This file does NOT belong to runtime inference.

Independent conditions through a common fixed actor form a two-edge path:
  held_by(key, actor) AND near(actor, door) => edit door.
There is intentionally NO direct key-door relation in the rule.
"""
from dataclasses import replace
import random
from twm.schema import Atom, World
from twm_v58.train import permutation_world


def independent_world(seed, *, keys=6, doors=7, family='basic', noise=0,
                      keep_prob=.65):
    rng=random.Random(seed*93+227)
    world,action=permutation_world(seed,keys=keys,doors=doors,edges=1)
    rule=world.rules[action.name]
    owned,link,near=rule.conditions
    facts={f for f in world.facts if f.pred!=link.pred}
    owned_values=[f for f in facts if f.pred==owned.pred and len(f.args)==2]
    near_values=[f for f in facts if f.pred==near.pred and len(f.args)==2]
    for fact in owned_values+near_values:
        if rng.random()>keep_prob:facts.discard(fact)
    conditions=(owned,near)
    if family in ('reverse','quad','pair_effect'):
        facts={Atom(f.pred,(f.args[1],f.args[0])) if f.pred==owned.pred and len(f.args)==2
               else f for f in facts}
        owned=Atom(owned.pred,(owned.args[1],owned.args[0]))
        conditions=(owned,near)
    if family=='quad':
        # A second, independently constraining condition on free target.
        p='f_'+str(seed)+'_quad'
        extra=Atom(p,('person','target','person','person'))
        for f in near_values:
            if f in facts and rng.random()<.85:
                facts.add(Atom(p,(action.args[0],f.args[1],action.args[0],action.args[0])))
        conditions=conditions+(extra,)
    if family=='pair_effect':
        add=Atom('open_pair_'+str(seed),('held','target'))
        remove=Atom('old_pair_'+str(seed),('held','target'))
        rule=replace(rule,additions=(add,),removals=(remove,))
        # Include existing true and false facts so both add and remove matter.
        ids=sorted(world.entities)
        for _ in range(min(24,len(ids)**2)):
            x,y=rng.choice(ids),rng.choice(ids)
            facts.add(Atom(remove.pred,(x,y)))
    for j in range(noise):
        elems=list(world.entities)
        f=Atom(f'irrelevant_{seed}_{j}',(rng.choice(elems),rng.choice(elems)))
        facts.add(f)
    return World(world.entities,frozenset(facts),{
        action.name:replace(rule,conditions=conditions)}),action


def counterfactual_rules(seed,*,keys=5,doors=5):
    from twm.schema import World
    w,a=independent_world(seed,keys=keys,doors=doors,keep_prob=1)
    rule=w.rules[a.name]
    substituted=Atom('counterfactual_absent_'+str(seed),rule.conditions[-1].args)
    mutated=replace(rule,conditions=rule.conditions[:-1]+(substituted,))
    return (w,a),(World(w.entities,w.facts,{a.name:mutated}),a)
