"""Independent semantic two-variable worlds, with renamed relation symbols.

Action names and predicate strings have no hardcoded role in neural prediction.
"""
import random
from twm.schema import Atom, Action, World
from .pair_world import PairRule


def key_door_world(seed,*,doors=3,keys=3,allow_alias=False):
    rng=random.Random(seed+831_010)
    prefix='pair'+str(seed)+'_'
    actor=prefix+'actor'
    key_ids=[prefix+f'item_{i}' for i in range(keys)]
    doors_ids=[prefix+f'mechanism_{i}' for i in range(doors)]
    objects=[actor]+key_ids+doors_ids
    rng.shuffle(objects)
    entities={e:'entity' for e in objects}
    symbols=[prefix+'rel_'+str(i) for i in range(5)]
    cond=(Atom(symbols[0],('actor','tool')),Atom(symbols[1],('tool','target')),
          Atom(symbols[2],('actor','target')))
    opened=Atom(symbols[3],('target',))
    locked=Atom(symbols[4],('target',))
    rule=PairRule('act',('actor',),('tool','target'),cond,(opened,),(locked,))
    facts={Atom(locked.pred,(d,)) for d in doors_ids}
    # Some held keys; links are randomized independently of presence/IDs.
    selected=set(rng.sample(key_ids,rng.randint(1,len(key_ids))))
    for k in selected:facts.add(Atom(cond[0].pred,(actor,k)))
    for k in key_ids:
        for d in doors_ids:
            if rng.random()<.3:facts.add(Atom(cond[1].pred,(k,d)))
    for d in doors_ids:
        if rng.random()<.75:facts.add(Atom(cond[2].pred,(actor,d)))
    # Distractor relations that share the same named predicates but wrong args.
    for _ in range(4):
        c=rng.choice(cond)
        facts.add(Atom(c.pred,tuple(rng.choice(objects) for _ in c.args)))
    if allow_alias:
        # A deliberately difficult case: both variables may be the same ID.
        facts.add(Atom(cond[0].pred,(actor,actor)))
        facts.add(Atom(cond[1].pred,(actor,actor)))
        facts.add(Atom(cond[2].pred,(actor,actor)))
    return World(entities,frozenset(facts),{'act':rule}),Action('act',(actor,))


def relational_effect_world(seed,*,family='pair'):
    """Independent effects addressing both free variables, not just doors."""
    from dataclasses import replace
    w,a=key_door_world(seed,doors=3,keys=3,allow_alias=(family=='alias'))
    r=w.rules[a.name]
    rng=random.Random(seed+22_011)
    mark='new_mark_'+str(seed)
    old='old_mark_'+str(seed)
    if family=='pair':
        add=Atom(mark,('tool','target'))
        remove=Atom(old,('tool','target'))
    elif family=='swapped':
        add=Atom(mark,('target','tool'))
        remove=Atom(old,('tool','target'))
    elif family=='quad':
        add=Atom(mark,('actor','tool','target','tool'))
        remove=Atom(old,('actor','tool','target','tool'))
    elif family=='alias':
        add=Atom(mark,('target','tool'))
        remove=Atom(mark,('tool','target'))
    else: raise ValueError(family)
    rule=replace(r,additions=(add,),removals=(remove,))
    objects=sorted(w.entities)
    facts=set(w.facts)
    for x in objects:
        for y in objects:
            env={'actor':a.args[0],'tool':x,'target':y}
            if rng.random()<.22:
                facts.add(Atom(add.pred,tuple(env[z] for z in add.args)))
            if rng.random()<.34:
                facts.add(Atom(remove.pred,tuple(env[z] for z in remove.args)))
    return World(w.entities,frozenset(facts),{a.name:rule}),a


def mixed_eight_step_story():
    """Original domain story with UNLOCK upgraded to bind key and door independently."""
    from twm_v54.world import RelationalRule
    ids=('Anna','Ben','red','blue','north','west','east','south')
    take=RelationalRule('take',('actor',),'target',
                        (Atom('key_near',('actor','target')),
                         Atom('available',('target',))),
                        (Atom('holds',('actor','target')),),
                        (Atom('available',('target',)),))
    transfer=RelationalRule('transfer',('giver','receiver'),'target',
                           (Atom('holds',('giver','target')),
                            Atom('allowed',('receiver','target'))),
                           (Atom('holds',('receiver','target')),),
                           (Atom('holds',('giver','target')),))
    unlock=PairRule('unlock',('actor',),('key','door'),
                   (Atom('holds',('actor','key')),
                    Atom('fits',('key','door')),
                    Atom('near',('actor','door'))),
                   (Atom('opened',('door',)),),
                   (Atom('locked',('door',)),))
    facts={Atom('key_near',('Anna','red')),Atom('available',('red',)),
           Atom('key_near',('Ben','blue')),Atom('available',('blue',)),
           Atom('allowed',('Ben','red')),
           Atom('fits',('red','north')),Atom('fits',('red','west')),
           Atom('fits',('blue','east')),
           Atom('near',('Anna','north')),Atom('near',('Ben','west')),
           Atom('near',('Ben','east')),
           *(Atom('locked',(x,)) for x in ('north','west','east','south'))}
    world=World({v:'entity' for v in ids},frozenset(facts),
                {'take':take,'transfer':transfer,'unlock':unlock})
    actions=[Action('unlock',('Anna',)),
             Action('take',('Anna',)),
             Action('unlock',('Anna',)),
             Action('transfer',('Anna','Ben')),
             Action('unlock',('Anna',)),
             Action('unlock',('Ben',)),
             Action('take',('Ben',)),
             Action('unlock',('Ben',))]
    return world,actions


def cyclic_story(cycles=8):
    """Longer autonomous trace with repeated nontrivial locking/unlocking."""
    w,actions=mixed_eight_step_story()
    close=PairRule('close',('actor',),('key','door'),
        (Atom('holds',('actor','key')),
         Atom('fits',('key','door')),
         Atom('near',('actor','door')),
         Atom('opened',('door',))),
        (Atom('locked',('door',)),),
        (Atom('opened',('door',)),))
    rules=dict(w.rules);rules['close']=close
    w=World(w.entities,w.facts,rules)
    actions=list(actions)
    for _ in range(cycles):
        actions.extend((Action('close',('Ben',)),Action('unlock',('Ben',))))
    return w,actions
