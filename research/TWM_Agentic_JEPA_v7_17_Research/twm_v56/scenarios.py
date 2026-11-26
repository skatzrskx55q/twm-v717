"""New, training-only worlds with grounded add/remove aliasing.

The teacher has its own module and is not imported from here; this module only
constructs structures. For every example, the semantic reference transition is
computed separately on the training side.
"""
from dataclasses import replace
import random
from twm.schema import Atom, World
from twm_v54.scenarios import sample


def collision_world(seed, *, family='mixed'):
    rng=random.Random(seed+89_719)
    base,action=sample(seed, family=family,targets=rng.randint(3,7),
                       n_clauses=rng.randint(1,4),arity4=rng.random()<.4,
                       force=rng.choice((True,False,None)))
    rule=base.rules[action.name]
    actor,tool=action.args
    # Four structurally different ways to alias one fact after variable binding;
    # neither pattern is provided as a grounded result to the runtime.
    form=rng.randrange(4)
    if form==0: add_args,del_args=('target','actor'),('actor','target'); alias=actor
    elif form==1: add_args,del_args=('target','tool'),('tool','target'); alias=tool
    elif form==2: add_args,del_args=('actor','target','tool'),('target','actor','tool'); alias=actor
    else:
        add_args,del_args=('tool','target','actor','target'),('tool','actor','target','actor'); alias=actor
    pred='overlap_'+str(rng.randrange(1_000_000))
    add=Atom(pred,add_args)
    remove=Atom(pred,del_args)
    replacement=replace(rule,additions=(add,),removals=(remove,))
    facts=set(base.facts)
    bind={'actor':actor,'tool':tool}
    def ground(template, target):
        b=dict(bind,target=target)
        return Atom(template.pred,tuple(b[x] for x in template.args))
    for target in base.entities:
        if rng.random()<.43: facts.add(ground(remove,target))
        if rng.random()<.43: facts.add(ground(add,target))
    # Half the worlds force the alias target to satisfy all conditions; other
    # worlds keep the conditions from the independent sampler to check no-ops.
    if rng.random()<.67:
        for c in rule.conditions:
            facts.add(ground(c,alias))
    else:
        cs=[c for c in rule.conditions if 'target' in c.args]
        if cs: facts.discard(ground(rng.choice(cs),alias))
    # A separate switch controls if the aliased fact is already in the world.
    aliased=ground(add,alias)
    if rng.random()<.5: facts.add(aliased)
    else: facts.discard(aliased)
    return World(base.entities,frozenset(facts),{action.name:replacement}),action
