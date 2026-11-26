"""TRAIN/EVAL ONLY. Synthetic rules, counterfactual pairs, oracle labels.

The v3.0 predictor never imports this module. Not representative of real-world
causal discovery: the transition semantics are explicitly declared in Rule.
"""
from __future__ import annotations
from dataclasses import dataclass
import random
from twm.schema import Atom,Rule,Action,World
from twm.oracle import step

@dataclass
class Trial:
    world:World
    action:Action
    truth:World
    valid:bool
    group:int
    variant:str


def distinct_atom(rng, vocabulary, args, arities, existing, predicate=None):
    for _ in range(300):
        arity=rng.choice(arities)
        chosen=tuple(rng.sample(args,k=min(arity,len(args))))
        atom=Atom(predicate if predicate is not None else rng.choice(vocabulary),chosen)
        if atom not in existing:return atom
    raise ValueError('Cannot construct unique fact')


def make_pair(seed:int,group:int=0,split='train',kind=None,condition_count=None):
    """Identical facts/action, two alternative *rules* and oracle outcomes."""
    rng=random.Random(seed)
    arities=(1,2,3) if split=='train' else (1,2,3,4)
    k=condition_count if condition_count is not None else (rng.choice((1,2,3)) if split=='train' else rng.choice((1,2,3,4,5,6)))
    nobjects=8 if split=='train' else rng.randint(8,16)
    ids=[f'{split}_entity_{seed}_{i}' for i in range(nobjects)]
    actids=tuple(ids[:4]);variables=('who','what','where','tool')
    action=Action('experiment',actids)
    vocab=[f'{split}_relation_{seed}_{i}' for i in range(14)]
    # All real background facts draw exclusively on the action arguments so
    # the declared rule can quantify over them, with extra distractor facts.
    facts=set()
    for _ in range(max(10,k+6)):
        facts.add(distinct_atom(rng,vocab[:8],actids,arities,facts))
    for _ in range(4):
        # Distractors involving unrelated objects.
        facts.add(distinct_atom(rng,vocab[:10],ids,arities,facts))
    present=rng.sample(sorted(a for a in facts if set(a.args)<=set(actids)),k)
    absent=[]
    for _ in range(k):
        absent.append(distinct_atom(rng,vocab[:8],actids,arities,set(facts)|set(absent)))

    # A fresh predicate can be introduced as an effect, irrespective of whether
    # its name occurred in previous state, examples or model vocabulary.
    additions=[]
    for _ in range(rng.randint(1,3)):
        additions.append(distinct_atom(rng,vocab[10:],actids,arities,
                                       set(facts)|set(additions)))
    deletions=rng.sample(present, rng.randint(0,min(2,len(present))))
    # World-specific rules are counterfactually varied while everything else
    # (including action and facts) stays *bitwise identical*.
    kind=kind or rng.choice(('condition_swap','effect_swap','deletion_swap'))
    good=tuple(Atom(a.pred,tuple(variables[actids.index(x)] for x in a.args)) for a in present)
    bad=tuple(Atom(a.pred,tuple(variables[actids.index(x)] for x in a.args)) for a in present[:-1]+[absent[0]])
    def var_atoms(atoms):
        return tuple(Atom(a.pred,tuple(variables[actids.index(x)] for x in a.args)) for a in atoms)
    plus=var_atoms(additions); minus=var_atoms(deletions)
    if kind=='condition_swap':
        r1=Rule('experiment',variables,good,plus,minus)
        r2=Rule('experiment',variables,bad,plus,minus)
    elif kind=='effect_swap':
        plus2=var_atoms([distinct_atom(rng,vocab[10:],actids,arities,
                                      set(additions)|set(facts))])
        r1=Rule('experiment',variables,good,plus,minus)
        r2=Rule('experiment',variables,good,plus2,tuple())
    elif kind=='deletion_swap':
        # Opposite transition for an existing fact.
        target=present[0]
        effect=var_atoms([target])
        r1=Rule('experiment',variables,good,plus,minus)
        r2=Rule('experiment',variables,good,tuple(),effect)
    else:raise ValueError(kind)
    world1=World({x:'entity' for x in ids},frozenset(facts),{'experiment':r1})
    world2=World({x:'entity' for x in ids},frozenset(facts),{'experiment':r2})
    truth1,v1=step(world1,action);truth2,v2=step(world2,action)
    if (truth1.facts==truth2.facts and v1==v2):
        raise AssertionError('Counterfactual pair did not change outcome')
    return Trial(world1,action,truth1,v1,group,kind),Trial(world2,action,truth2,v2,group,kind)


def make_dataset(seed=30001,groups=512,split='train',kind=None,condition_count=None):
    rng=random.Random(seed)
    data=[]
    for j in range(groups):
        data.extend(make_pair(rng.randrange(2**31),group=j,split=split,
                              kind=kind,condition_count=condition_count))
    return data
