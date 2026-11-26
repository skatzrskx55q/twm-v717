"""Independent evaluation of zero-shot two-variable neural composition."""
from dataclasses import replace
import torch
from twm.schema import World, Atom
from .pair_scenarios import key_door_world,relational_effect_world
from .pair_teacher import reference_next_pair
from .pair_inference import predict_pair,build_pair_query
from .inference import predict_query


def reversed_conditions_world(seed):
    w,a=key_door_world(seed)
    r=w.rules[a.name]
    old=r.conditions
    new=(Atom(old[0].pred,('tool','actor')),
         Atom(old[1].pred,('target','tool')),
         Atom(old[2].pred,('target','actor')))
    mapping={x.pred:i for i,x in enumerate(old)}
    # Transform facts consistently; no loss of original semantics.
    facts=set()
    for f in w.facts:
        if f.pred in mapping and len(f.args)==2:
            facts.add(Atom(f.pred,tuple(reversed(f.args))))
        else:facts.add(f)
    return World(w.entities,frozenset(facts),{a.name:replace(r,conditions=new)}),a


def changed_law_pair(seed):
    w,a=relational_effect_world(seed,family='pair')
    r=w.rules[a.name]
    template=r.additions[0]
    changed=Atom(template.pred,('target','tool'))
    new=World(w.entities,w.facts,{a.name:replace(r,additions=(changed,))})
    return (w,a),(new,a)


@torch.no_grad()
def evaluate_pair(model,*,start=75_000_000,count=80):
    stats={}
    generators={'doors':key_door_world,
        'rel_pair':lambda s:relational_effect_world(s,family='pair'),
        'rel_swapped':lambda s:relational_effect_world(s,family='swapped'),
        'rel_quad':lambda s:relational_effect_world(s,family='quad'),
        'rel_alias':lambda s:relational_effect_world(s,family='alias'),
        'reversed_conditions':reversed_conditions_world}
    for name,gen in generators.items():
        exact=changed=changed_exact=no_op=noop_exact=tp=fp=fn=0
        for seed in range(start,start+count):
            w,a=gen(seed)
            gold=reference_next_pair(w,a)
            pred,_=predict_pair(model,w,a)
            ok=pred.facts==gold.facts
            changed_now=gold.facts!=w.facts
            exact+=int(ok)
            if changed_now:changed+=1;changed_exact+=int(ok)
            else:no_op+=1;noop_exact+=int(ok)
            true=w.facts^gold.facts;pr=w.facts^pred.facts
            tp+=len(true&pr);fp+=len(pr-true);fn+=len(true-pr)
        stats[name]={'exact':exact,'total':count,'changed':changed,
            'changed_exact':changed_exact,'no_op':no_op,'noop_exact':noop_exact,
            'edit_tp':tp,'edit_fp':fp,'edit_fn':fn}
    both=different=discriminating=0
    for seed in range(start+100_000,start+100_000+count):
        (wa,a),(wb,b)=changed_law_pair(seed)
        ga=reference_next_pair(wa,a)
        gb=reference_next_pair(wb,b)
        if ga.facts==gb.facts:continue
        pa,_=predict_pair(model,wa,a)
        pb,_=predict_pair(model,wb,b)
        discriminating+=1
        both+=int(pa.facts==ga.facts and pb.facts==gb.facts)
        different+=int(pa.facts!=pb.facts)
    stats['law_swap']={'both_exact':both,'discriminating':discriminating,
                       'different_predictions':different}
    return stats


@torch.no_grad()
def ablate_relation_evidence(model,*,start=76_000_000,count=40):
    exact=baseline=discriminating=0
    for seed in range(start,start+count):
        w,a=key_door_world(seed)
        gold=reference_next_pair(w,a)
        q=build_pair_query(w,a)
        correct,_=predict_query(model,w,q)
        baseline+=int(correct.facts==gold.facts)
        # The second clause is tool-target compatibility; blind it, without
        # changing the rule or any actual facts.
        q.pointer.features[:,1,:,:]=0
        broken,_=predict_query(model,w,q)
        exact+=int(broken.facts==gold.facts)
        discriminating+=int(correct.facts!=broken.facts)
    return {'baseline_exact':baseline,'ablated_exact':exact,'total':count,
            'different_predictions':discriminating}
