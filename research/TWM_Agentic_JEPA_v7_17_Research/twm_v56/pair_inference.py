"""Bounded two-free-variable neural binding with no semantic rule evaluator.

Enumerates candidate variable PAIRS and individual literal equality features.
Both rule satisfaction and edit outcomes come exclusively from neural weights.
This is O(N^2) and is intentionally NOT an unbounded general solution.
"""
from itertools import product
import numpy as np
import torch
from twm.schema import Atom
from twm_v54.inference import Query as PointerQuery
from twm_v55.inference import Query as JointQuery
from .pair_world import validate_pair
from .inference import predict_query

MAX_ENTITIES=12
MAX_ATOMS=4096
MAX_PAIRS=12000


def build_pair_query(world,action,*,max_entities=MAX_ENTITIES,
                     max_atoms=MAX_ATOMS,max_pairs=MAX_PAIRS):
    rule=validate_pair(world,action)
    entities=tuple(sorted(world.entities))
    if len(entities)>max_entities or len(world.facts)>96:
        raise ValueError('Two-variable prototype capacity exceeded')
    bindings=tuple(product(entities,repeat=2))
    observed=tuple(sorted(world.facts))
    k=max(1,len(rule.conditions));s=max(1,len(observed))
    # [binding, clause, observed fact, individual equality/arity features]
    array=np.zeros((len(bindings),k,s,10),dtype=np.float32)
    maps=tuple(dict(zip(rule.params+rule.free_vars,action.args+binding))
               for binding in bindings)
    for ci,clause in enumerate(rule.conditions):
        for fi,fact in enumerate(observed):
            array[:,ci,fi,0]=float(clause.pred==fact.pred)
            array[:,ci,fi,1]=float(len(clause.args)==len(fact.args))
            for bi,subst in enumerate(maps):
                for j,var in enumerate(clause.args):
                    if j<len(fact.args):
                        array[bi,ci,fi,2+j]=float(subst[var]==fact.args[j])
                    array[bi,ci,fi,6+j]=1.
    ptr=PointerQuery(torch.from_numpy(array),
            torch.ones(s,dtype=torch.bool) if observed else torch.zeros(1,dtype=torch.bool),
            torch.ones(len(rule.conditions),dtype=torch.bool),
            torch.ones(len(bindings),dtype=torch.bool),bindings)
    templates=tuple((a,1.,0.) for a in rule.additions)+tuple((a,0.,1.) for a in rule.removals)
    signatures=tuple(sorted({(a.pred,len(a.args)) for a,_,_ in templates}))
    atoms=[];atom_ids={};pairs=[]
    for bi,binding in enumerate(bindings):
        names=tuple(dict.fromkeys((*action.args,*binding)))
        for pred,arity in signatures:
            for args in product(names,repeat=arity):
                atom=Atom(pred,args)
                ai=atom_ids.get(atom)
                if ai is None:
                    ai=len(atoms);atom_ids[atom]=ai;atoms.append(atom)
                    if len(atoms)>max_atoms:raise ValueError('Atom capacity exceeded')
                pairs.append((bi,ai))
                if len(pairs)>max_pairs:raise ValueError('Pair capacity exceeded')
    x=np.zeros((len(pairs),len(templates),12),dtype=np.float32)
    present=np.zeros((len(pairs),1),dtype=np.float32)
    for row,(bi,ai) in enumerate(pairs):
        atom=atoms[ai];env=maps[bi]
        present[row,0]=float(atom in world.facts)
        for ei,(t,add,remove) in enumerate(templates):
            x[row,ei,0]=float(atom.pred==t.pred)
            x[row,ei,1]=float(len(atom.args)==len(t.args))
            for j,var in enumerate(t.args):
                if j<len(atom.args):
                    x[row,ei,2+j]=float(atom.args[j]==env[var])
                    x[row,ei,6+j]=1.
            x[row,ei,10]=add;x[row,ei,11]=remove
    return JointQuery(ptr,tuple(atoms),bindings,
            torch.tensor([b for b,_ in pairs],dtype=torch.long),
            torch.tensor([ai for _,ai in pairs],dtype=torch.long),
            torch.from_numpy(x),torch.from_numpy(present),len(templates))


@torch.no_grad()
def predict_pair(model,world,action):
    q=build_pair_query(world,action)
    return predict_query(model,world,q)


@torch.no_grad()
def mixed_predict(model,world,action):
    """Dispatch only on REPRESENTATION type, not rule applicability."""
    from .pair_world import PairRule
    from .inference import predict
    if isinstance(world.rules.get(action.name),PairRule):
        return predict_pair(model,world,action)
    return predict(model,world,action)


@torch.no_grad()
def mixed_rollout(model,world,actions):
    result=[]
    for act in actions:
        world,_=mixed_predict(model,world,act)
        result.append(world)
    return result
