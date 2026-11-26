"""Unseen rule schemas, verbs, predicates, action lengths and distractor graphs.

All examples are synthetic; oracle is solely a source of held-out labels.
This is a harder OOD test than merely changing the spelling of `fits`.
"""
import random
from twm.schema import Atom,Rule,Action,World,bind_pattern
from twm.oracle import step as oracle_step


def novel_world(rng,k=3,distractors=18,valid=True):
    nvars=rng.randint(1,4)
    names=('hadron','widget','spark','flux','chamber','portal','artifact','prism')
    entities={f'entity_{rng.getrandbits(48):012x}':rng.choice(names)
              for _ in range(rng.randint(7,12))}
    ids=list(entities)
    chosen=rng.sample(ids,nvars)
    params=tuple('p'+str(i) for i in range(nvars))
    action_name='operate_'+str(rng.getrandbits(24))
    action=Action(action_name,tuple(chosen))
    def pattern(name):
        arity=rng.randint(1,min(4,nvars))
        return Atom(name,tuple(rng.choice(params) for _ in range(arity)))
    conditions=tuple(pattern('requires_'+str(i)+'_'+str(rng.getrandbits(24))) for i in range(k))
    # Effects share the same normal declarative grammar, but predicate names are unseen.
    addition=pattern('changed_'+str(rng.getrandbits(24)))
    removal=pattern('ready_'+str(rng.getrandbits(24)))
    rule=Rule(action_name,params,conditions,(addition,),(removal,))
    facts=set(bind_pattern(a,rule,action) for a in conditions)
    facts.add(bind_pattern(removal,rule,action))
    for _ in range(distractors):
        # Irrelevant facts plus close negative near-miss predicates/argument bindings.
        if conditions and rng.random()<.5:
            candidate=rng.choice(conditions)
            b=bind_pattern(candidate,rule,action)
            args=list(b.args)
            j=rng.randrange(len(args))
            args[j]=rng.choice([x for x in ids if x!=args[j]])
            facts.add(Atom(b.pred,tuple(args)))
        else:
            arity=rng.randint(1,4)
            facts.add(Atom('noise_'+str(rng.getrandbits(24)),tuple(rng.choice(ids) for _ in range(arity))))
    if not valid:
        if conditions:
            to_remove=bind_pattern(rng.choice(conditions),rule,action)
            facts.remove(to_remove)
        else:
            # No-rule negative exercises the no-matching-rule branch.
            return World(entities,frozenset(facts),{}),action
    return World(entities,frozenset(facts),{action_name:rule}),action


def novel_score(model,n=80,seed=333,k=3,distractors=18):
    rng=random.Random(seed)
    correct=exact=tp=fp=fn=0
    for i in range(n):
        world,action=novel_world(rng,k,distractors,valid=bool(i%2))
        truth,ok=oracle_step(world,action)
        forecast,pred_ok,_=model.predict(world,action)
        correct+=int(ok==pred_ok)
        exact+=int(truth.facts==forecast.facts)
        changes=world.facts.symmetric_difference(truth.facts)
        pred_changes=world.facts.symmetric_difference(forecast.facts)
        tp+=len(changes&pred_changes)
        fp+=len(pred_changes-changes)
        fn+=len(changes-pred_changes)
    return dict(rule_condition_count=k,distractors=distractors,n=n,
                valid_acc=correct/n,exact_state_acc=exact/n,
                edits_tp=tp,edits_fp=fp,edits_fn=fn)
