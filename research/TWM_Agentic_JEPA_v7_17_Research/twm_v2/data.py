"""Controlled counterfactual pairs: facts, entities, action unchanged; rule changed.

Oracle can be used in THIS TRAINING DATA module, but never in model.py.
"""
import random
from twm.data import make_world, rules_for, sample_example, episode, all_actions
from twm.schema import World, Atom, Action
from twm.oracle import step as oracle_step


def paired_worlds(rng:random.Random,split='train'):
    world=make_world(rng,split)
    actor=next(x for x,t in world.entities.items() if t=='actor')
    item=next(x for x,t in world.entities.items() if t not in ('actor','door','room'))
    door=next(x for x,t in world.entities.items() if t=='door')
    room=next(x for x,t in world.entities.items() if t=='room')
    positive_pred, negative_pred=(('fits','powers') if split in ('train','swap')
                                   else ('harmonizes','resonates'))
    if split=='train' and rng.random()<.5:
        positive_pred,negative_pred=negative_pred,positive_pred
    facts=set(world.facts)
    # Preserve unrelated facts; ensure the *only relevant* positive/negative
    # difference comes from which predicate the stated unlock rule requires.
    facts.difference_update({x for x in facts if (x.pred=='at' and x.args[0]==actor)
                             or (x.pred=='near' and x.args[0]==door)
                             or (x.pred=='at' and x.args[0]==item)
                             or (x.pred in (positive_pred,negative_pred) and x.args==(item,door))})
    facts.update({Atom('at',(actor,room)),Atom('has',(actor,item)),
                  Atom('near',(door,room)),Atom('locked',(door,)),
                  Atom(positive_pred,(item,door))})
    facts.discard(Atom('unlocked',(door,)))
    pos=World(world.entities,frozenset(facts),rules_for(positive_pred))
    neg=World(world.entities,frozenset(facts),rules_for(negative_pred))
    action=Action('unlock',(actor,item,door,room))
    target_pos,ok_pos=oracle_step(pos,action)
    target_neg,ok_neg=oracle_step(neg,action)
    assert ok_pos and not ok_neg and pos.facts==neg.facts
    return pos,neg,action,target_pos,target_neg
