"""Training-only effect augmentation; v5.4 independent holdout is NEVER used here."""
import random
from twm.schema import Atom, World
from twm_v54.world import RelationalRule
from twm_v54.scenarios import sample

EFFECT_FORMS=(('target',),('actor','target'),('target','tool'),
              ('target','actor','target'),('tool','target','actor'),
              ('target','actor','target','tool'),('tool','target','tool','actor'))

def training_world(seed,force=None):
    r=random.Random(seed+7_711_379)
    world,action=sample(seed,targets=r.randint(3,7),force=force,
                         n_clauses=r.randint(1,5),arity4=r.random()<.5)
    if r.random()<.12: return world,action
    rule=world.rules[action.name]
    form_a=r.choice(EFFECT_FORMS)
    form_r=r.choice(EFFECT_FORMS)
    add=Atom('effect_'+str(r.randrange(40_000)),form_a)
    rem=Atom('remove_'+str(r.randrange(40_000)),form_r)
    replacements=RelationalRule(rule.action,rule.params,rule.free_var,rule.conditions,
                      (add,), (rem,) if r.random()<.82 else ())
    binder=dict(zip(rule.params,action.args))
    facts=set(world.facts)
    entities=sorted(world.entities)
    for ent in entities:
        binder[rule.free_var]=ent
        # Exercise preservation, real removals and already-present additions.
        if replacements.removals and r.random()<.5:
            facts.add(Atom(rem.pred,tuple(binder[x] for x in rem.args)))
        if r.random()<.35:
            facts.add(Atom(add.pred,tuple(binder[x] for x in add.args)))
    return World(world.entities,frozenset(facts),{action.name:replacements}), action
