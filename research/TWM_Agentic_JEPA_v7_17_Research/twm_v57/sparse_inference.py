"""Candidate-limited pair inference; editing remains wholly v5.6 neural.

Unlike v5.6 we do NOT construct all N*N bindings. Candidate fact tuples are
still expanded within the selected bindings, which is a known separate cost.
No teacher/ground-truth condition solver is imported in this module.
"""
from itertools import product
import numpy as np
import torch
from twm.schema import Atom
from twm_v54.inference import Query as PointerQuery
from twm_v55.inference import Query as JointQuery
from twm_v56.pair_world import validate_pair,PairRule
from twm_v56.inference import predict_query
from twm_v56.inference import predict as predict_single
from .retriever import propose_bindings,propose_adaptive


def build_sparse_pair_query(world,action,bindings,*,max_entities=256,max_atoms=50000,
                            max_pairs=150000,max_facts=1024):
    rule=validate_pair(world,action)
    entities=tuple(sorted(world.entities))
    if len(entities)>max_entities or len(world.facts)>max_facts:
        raise ValueError('Sparse prototype entity/fact capacity exceeded')
    binding_set=set(bindings)
    if not binding_set or any(len(t)!=2 or any(v not in world.entities for v in t)
                              for t in binding_set):
        raise ValueError('Bindings must contain known entity pairs')
    bindings=tuple(sorted(binding_set))
    observed=tuple(sorted(world.facts));c=max(1,len(rule.conditions));s=max(1,len(observed))
    xptr=np.zeros((len(bindings),c,s,10),dtype=np.float32)
    maps=tuple(dict(zip(rule.params+rule.free_vars,action.args+pair)) for pair in bindings)
    for ci,clause in enumerate(rule.conditions):
        for fi,fact in enumerate(observed):
            xptr[:,ci,fi,0]=float(clause.pred==fact.pred)
            xptr[:,ci,fi,1]=float(len(clause.args)==len(fact.args))
            for bi,env in enumerate(maps):
                for j,var in enumerate(clause.args):
                    if j<len(fact.args):xptr[bi,ci,fi,2+j]=float(env[var]==fact.args[j])
                    xptr[bi,ci,fi,6+j]=1.
    ptr=PointerQuery(torch.from_numpy(xptr),
           torch.tensor([True]*len(observed) if observed else [False]),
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
                    if len(atoms)>max_atoms:raise ValueError('Sparse atom capacity exceeded')
                pairs.append((bi,ai))
                if len(pairs)>max_pairs:raise ValueError('Sparse candidate pair capacity exceeded')
    features=np.zeros((len(pairs),len(templates),12),dtype=np.float32)
    present=np.zeros((len(pairs),1),dtype=np.float32)
    for row,(bi,ai) in enumerate(pairs):
        atom=atoms[ai];env=maps[bi]
        present[row,0]=float(atom in world.facts)
        for ei,(t,add,remove) in enumerate(templates):
            features[row,ei,0]=float(atom.pred==t.pred)
            features[row,ei,1]=float(len(atom.args)==len(t.args))
            for j,var in enumerate(t.args):
                if j<len(atom.args):features[row,ei,2+j]=float(atom.args[j]==env[var])
                features[row,ei,6+j]=1.
            features[row,ei,10]=add;features[row,ei,11]=remove
    return JointQuery(ptr,tuple(atoms),bindings,
          torch.tensor([b for b,_ in pairs],dtype=torch.long),
          torch.tensor([ai for _,ai in pairs],dtype=torch.long),
          torch.from_numpy(features),torch.from_numpy(present),len(templates))


@torch.no_grad()
def predict_sparse(model,retriever,world,action,*,budget=6,adaptive=False,
                   max_per_role=16,score_threshold=0.0):
    if adaptive:
        selected,logits=propose_adaptive(retriever,world,action,
                     max_per_role=max_per_role,score_threshold=score_threshold)
    else:
        selected,logits=propose_bindings(retriever,world,action,budget=budget)
    pairs=list(product(*selected))
    q=build_sparse_pair_query(world,action,pairs)
    result,metadata=predict_query(model,world,q)
    metadata.update({'selected_roles':selected,'retrieval_budget':budget,
                     'proposed_bindings':len(pairs),
                     'world_entities':len(world.entities),'adaptive':adaptive})
    return result,metadata


@torch.no_grad()
def predict_mixed(model,retriever,world,action,*,budget=6,adaptive=False):
    if isinstance(world.rules.get(action.name),PairRule):
        return predict_sparse(model,retriever,world,action,budget=budget,adaptive=adaptive)
    return predict_single(model,world,action)


@torch.no_grad()
def rollout_mixed(model,retriever,world,actions,*,budget=6,adaptive=False):
    predicted=[]
    for a in actions:
        world,metadata=predict_mixed(model,retriever,world,a,budget=budget,adaptive=adaptive)
        predicted.append(world)
    return predicted
