"""Independent hand-authored structural family, absent from v5.4 training.

Unlike scenarios.sample this family has repeated bound variables within atoms,
non-unary effects using both actor/tool and free target, and near miss facts.
"""
import random
from twm.schema import World, Action, Atom
from .world import RelationalRule, instantiate
from .teacher import reference_next, reference_selected
from .inference import encode, collate, predict
import torch


def independent_world(seed, targets=11, *, family='repeated'):
    rng=random.Random(seed)
    objects=['agent_'+str(seed),'device_'+str(seed)]+['item_'+str(seed)+'_'+str(i) for i in range(targets)]
    agent,device=objects[:2]
    entities={name:'arbitrary' for name in rng.sample(objects,len(objects))}
    if family == 'repeated':
        conditions=(Atom('loop',('target','target')),
                    Atom('three_hop',('tool','target','target')),
                    Atom('view',('target','actor')))
    elif family == 'four':
        conditions=(Atom('quad',('target','actor','target','tool')),
                    Atom('reverse',('target','tool')),
                    Atom('pending',('target',)))
    elif family == 'single':
        conditions=(Atom('loop',('target','target')),)
    else:
        raise ValueError(family)
    rule=RelationalRule('apply',('actor','tool'),'target',conditions,
                        (Atom('assigned',('actor','target')),
                         Atom('receipt',('target','tool'))),
                        (Atom('pending_out',('target',)),))
    action=Action('apply',(agent,device))
    facts=set()
    winners=set(rng.sample(objects[2:],rng.randrange(1, min(4,targets)+1)))
    for ent in objects[2:]:
        for clause in conditions:
            b=instantiate(clause,rule,action,ent)
            if ent in winners or rng.random() < .7:
                facts.add(b)
        if ent not in winners:
            facts.discard(instantiate(rng.choice(conditions),rule,action,ent))
        # Deletion effects can have real changes.
        facts.add(Atom('pending_out',(ent,)))
    # Near-misses: every predicate can appear in a wrong binding or wrong order.
    for clause in conditions:
        for _ in range(12):
            args=tuple(rng.choice(objects) for _ in clause.args)
            facts.add(Atom(clause.pred,args))
    # Relation vocabulary completely disjoint from training generator predicates.
    for i in range(6):
        facts.add(Atom('untouched_'+str(i),(rng.choice(objects),)))
    return World(entities,frozenset(facts),{'apply':rule}),action


@torch.no_grad()
def assess(model, *, start=9_100_000, count=150, family='repeated', targets=11):
    total=exact=pointer=changed=changed_exact=0
    tp=fp=fn=0
    for seed in range(start,start+count):
        w,a=independent_world(seed,targets=targets,family=family)
        predicted,log=predict(model,w,a)
        expected=reference_next(w,a)
        gold=set(reference_selected(w,a))
        got=set(log['selected'])
        exact+=int(predicted.facts==expected.facts)
        pointer+=int(got==gold)
        changed+=int(expected.facts!=w.facts)
        changed_exact+=int(expected.facts!=w.facts and predicted.facts==expected.facts)
        tp+=len(got & gold);fp+=len(got-gold);fn+=len(gold-got)
        total+=1
    return dict(exact=exact,total=total,pointer_exact=pointer,
                changed_exact=changed_exact,changed_total=changed,
                tp=tp,fp=fp,fn=fn)


@torch.no_grad()
def single_fact_counterfactuals(model, *, start=10_100_000, count=100):
    both=diff=attempt=0
    for seed in range(start,start+count):
        w,a=independent_world(seed)
        rule=w.rules[a.name]
        gold=set(reference_selected(w,a))
        target=next((x for x in sorted(gold) if x not in a.args),None)
        if target is None:
            continue
        missing=instantiate(rule.conditions[0],rule,a,target)
        if missing not in w.facts:
            continue
        changed=w.with_facts(w.facts-{missing})
        original_pred,_=predict(model,w,a)
        alt_pred,_=predict(model,changed,a)
        original_gold=reference_next(w,a)
        alt_gold=reference_next(changed,a)
        both+=int(original_pred.facts==original_gold.facts and alt_pred.facts==alt_gold.facts)
        diff+=int(original_pred.facts!=alt_pred.facts)
        attempt+=1
    return dict(both_exact=both,changed_predictions=diff,total=attempt)


@torch.no_grad()
def ablations(model, *, start=11_100_000, count=100):
    results={}
    for ablation in ('none','predicate','argument','all'):
        correct=0; selected=0
        for seed in range(start,start+count):
            w,a=independent_world(seed)
            q=encode(w,a)
            data=list(collate([q]))
            if ablation in ('predicate','all'):
                data[0][...,0:2]=0
            if ablation in ('argument','all'):
                data[0][...,2:6]=0
            probs=model(*data).sigmoid()[0,:len(q.entities)]
            found={name for name,score in zip(q.entities,probs) if score.item()>=.5}
            correct+=found==set(reference_selected(w,a))
            selected+=len(found)
        results[ablation]={'pointer_exact':correct,'total':count,'total_selected':selected}
    return results
