"""Hand-authored tests of unseen effect addressing and counterfactual laws.

These are NOT included in the v5.5 training generator. Teacher use is confined
here to assessment; inference and model modules import neither teacher nor this.
"""
from dataclasses import replace
import random
import torch
from twm.schema import Atom, Action, World
from twm_v54.holdout import independent_world
from twm_v54.teacher import reference_next
from .inference import predict, build_query


def novel_effect_world(seed, *, kind='reverse'):
    rng=random.Random(seed+9_113)
    w,a=independent_world(seed,targets=10,family=rng.choice(('repeated','four','single')))
    r=w.rules[a.name]
    # Effect signatures/positions absent from training: reversed actor/target;
    # fourth-position target and repeated variable crossing across positions.
    if kind=='reverse':
        add=Atom('unseen_result',('target','actor'))
        rem=Atom('old_marker',('tool','target'))
    elif kind=='fourth':
        add=Atom('unseen_five',('actor','tool','actor','target'))
        rem=Atom('old_four',('target','tool','actor','target'))
    elif kind=='samepred':
        add=Atom('shared',('target','actor'))
        rem=Atom('shared',('actor','target'))
    else:
        raise ValueError(kind)
    ids=list(w.entities)
    facts=set(w.facts)
    binding=dict(zip(r.params,a.args))
    for ent in ids:
        b={**binding,r.free_var:ent}
        if rng.random()<.65:
            facts.add(Atom(rem.pred,tuple(b[x] for x in rem.args)))
        if rng.random()<.35:
            facts.add(Atom(add.pred,tuple(b[x] for x in add.args)))
    return World(w.entities,frozenset(facts),{a.name:replace(r,additions=(add,),removals=(rem,))}), a


def law_flip_pair(seed):
    """Same state/action; replace declared effect with opposite operation."""
    w,a=independent_world(seed,family='repeated')
    r=w.rules[a.name]
    # Some matching facts exist, some do not: different laws must diverge.
    template=Atom('law_flip',('target','actor'))
    actor=a.args[0]
    facts=set(w.facts)
    for i,e in enumerate(sorted(w.entities)):
        if i%2==0:facts.add(Atom('law_flip',(e,actor)))
    original=World(w.entities,frozenset(facts),{a.name:replace(r,additions=(template,),removals=())})
    alternative=World(w.entities,frozenset(facts),{a.name:replace(r,additions=(),removals=(template,))})
    return (original,a),(alternative,a)


@torch.no_grad()
def assess_novel(model,*,count=100,start=31_000_000):
    results={}
    for family in ('reverse','fourth','samepred'):
        total=changed=changed_correct=exact=0
        tp=fp=fn=0
        for seed in range(start,start+count):
            w,a=novel_effect_world(seed,kind=family)
            expected=reference_next(w,a)
            got,_=predict(model,w,a)
            change=w.facts^expected.facts
            estimated=w.facts^got.facts
            exact+=int(expected.facts==got.facts)
            changed+=int(bool(change))
            changed_correct+=int(bool(change) and expected.facts==got.facts)
            tp+=len(change&estimated);fp+=len(estimated-change);fn+=len(change-estimated)
            total+=1
        results[family]={'exact':exact,'total':total,'changed':changed,
                          'changed_exact':changed_correct,'edit_tp':tp,'edit_fp':fp,'edit_fn':fn}
    return results


@torch.no_grad()
def assess_flip(model,*,count=100,start=33_000_000):
    both=first=second=differ=discriminating=0
    for seed in range(start,start+count):
        (w,a),(alt,aa)=law_flip_pair(seed)
        gt1=reference_next(w,a);gt2=reference_next(alt,aa)
        guess1,_=predict(model,w,a);guess2,_=predict(model,alt,aa)
        if gt1.facts==gt2.facts: continue
        discriminating+=1
        ok1=guess1.facts==gt1.facts;ok2=guess2.facts==gt2.facts
        both+=int(ok1 and ok2);first+=int(ok1);second+=int(ok2)
        differ+=int(guess1.facts!=guess2.facts)
    return dict(both_exact=both,total=discriminating,first_exact=first,
                second_exact=second,different_predictions=differ)


@torch.no_grad()
def ablations(model,*,count=40,start=35_000_000):
    results={}
    for which in ('none','pointer','identity','operation'):
        exact=tp=fp=fn=0
        for seed in range(start,start+count):
            w,a=novel_effect_world(seed,kind='samepred')
            q=build_query(w,a)
            if which=='pointer': q.pointer.features[:,:,:,0:6]=0
            if which=='identity': q.structural[:,:,0:10]=0
            if which=='operation': q.structural[:,:,10:12]=0
            scores=model(q).softmax(-1).cpu()
            best=torch.zeros((len(q.atoms),2))
            for i,ai in enumerate(q.atom_indices.tolist()):
                best[ai]=torch.maximum(best[ai],scores[i,:,1:].max(0).values)
            facts=set(w.facts)
            for i,atom in enumerate(q.atoms):
                confidence,which_op=best[i].max(0)
                if confidence<.5:continue
                if which_op.item()==0:facts.add(atom)
                else:facts.discard(atom)
            gold=reference_next(w,a)
            exact+=int(facts==gold.facts)
            edit_true=w.facts^gold.facts
            edit_guess=w.facts^frozenset(facts)
            tp+=len(edit_true&edit_guess)
            fp+=len(edit_guess-edit_true)
            fn+=len(edit_true-edit_guess)
        results[which]={'exact':exact,'total':count,'tp':tp,'fp':fp,'fn':fn}
    return results
