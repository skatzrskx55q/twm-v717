"""Neural retrieval of free-variable candidates, WITHOUT any teacher at runtime.

Runtime computes literal identity/arity features from the declared syntax; it
never grounds complete conditions or instantiates a rule effect. The learned
network scores candidate roles independently. This is a bounded heuristic,
NOT a proof that the discarded entity combinations are inactive.
"""
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from twm_v56.pair_world import validate_pair


@dataclass
class RoleQuery:
    features: torch.Tensor  # [2, N, C, S, 10]
    relevant: torch.Tensor  # [2, C] -- clauses in which this role appears
    fact_mask: torch.Tensor  # [S]
    entities: tuple


def role_query(world, action):
    rule=validate_pair(world, action)
    entities=tuple(sorted(world.entities))
    facts=tuple(sorted(world.facts))
    n=len(entities); c=len(rule.conditions); s=max(1,len(facts))
    x=np.zeros((2,n,c,s,10),dtype=np.float32)
    relevant=np.zeros((2,c),dtype=np.bool_)
    env_action=dict(zip(rule.params, action.args))
    for ri,role in enumerate(rule.free_vars):
        for ci,clause in enumerate(rule.conditions):
            if role not in clause.args: continue
            relevant[ri,ci]=True
            for fi,fact in enumerate(facts):
                x[ri,:,ci,fi,0]=float(clause.pred==fact.pred)
                x[ri,:,ci,fi,1]=float(len(clause.args)==len(fact.args))
                for arg_idx,var in enumerate(clause.args):
                    if arg_idx >= 4: raise ValueError('At most 4 relation arguments')
                    if var==role:
                        if arg_idx<len(fact.args):
                            x[ri,:,ci,fi,2+arg_idx]=[float(e==fact.args[arg_idx]) for e in entities]
                        x[ri,:,ci,fi,6+arg_idx]=1.
                    elif var in env_action:
                        if arg_idx<len(fact.args):
                            x[ri,:,ci,fi,2+arg_idx]=float(env_action[var]==fact.args[arg_idx])
                        x[ri,:,ci,fi,6+arg_idx]=1.
                    # The OTHER free variable remains unbound; its values are
                    # never used to resolve the complete clause in this stage.
    return RoleQuery(torch.from_numpy(x),torch.from_numpy(relevant),
                     torch.tensor([True]*len(facts) if facts else [False]),entities)


class RoleRetriever(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.fact_match=nn.Sequential(nn.Linear(10,width),nn.GELU(),
                                      nn.Linear(width,width),nn.GELU(),nn.Linear(width,1))
        self.aggregate=nn.Sequential(nn.Linear(5,width),nn.GELU(),
                                     nn.Linear(width,1))

    def forward(self,query):
        logits=self.fact_match(query.features).squeeze(-1)
        logits=logits.masked_fill(~query.fact_mask[None,None,None,:],-50.)
        evidence=logits.max(-1).values.sigmoid() # [role,entity,clause]
        relevant=query.relevant[:,None,:]
        counts=relevant.sum(-1).clamp(min=1)
        mean=(evidence*relevant).sum(-1)/counts
        least=evidence.masked_fill(~relevant,1.).min(-1).values
        most=evidence.masked_fill(~relevant,0.).max(-1).values
        spread=most-least
        features=torch.stack((mean,least,most,spread,
                counts.expand_as(mean).float()/6.),dim=-1)
        return self.aggregate(features).squeeze(-1) # [role,entity]

    def loss(self, query, labels, pos_weight=5.0):
        pred=self(query)
        return F.binary_cross_entropy_with_logits(pred,labels.float(),
                    pos_weight=pred.new_tensor(pos_weight))


def propose_bindings(retriever,world,action,*,budget=6,threshold=None):
    """Top-K per role; no cartesian product over the full entity set.

    Threshold is optional, and explicitly non-guaranteed. Default top-K
    retains the strongest candidates even in worlds with no eligible binding.
    """
    if budget<1: raise ValueError('budget must be positive')
    q=role_query(world,action)
    dev=next(retriever.parameters()).device
    retriever.eval()
    with torch.no_grad():
        inp=RoleQuery(q.features.to(dev),q.relevant.to(dev),q.fact_mask.to(dev),q.entities)
        logits=retriever(inp).cpu()
    top=[]
    for role in range(2):
        ranked=sorted(range(len(q.entities)),key=lambda i:(-float(logits[role,i]),q.entities[i]))
        chosen=ranked[:budget]
        if threshold is not None:
            chosen=[i for i in chosen if float(logits[role,i])>=threshold]
        top.append(tuple(q.entities[i] for i in chosen))
    return top,logits


def propose_adaptive(retriever,world,action,*,max_per_role=16,
                     min_per_role=1,score_threshold=0.0):
    """Score-driven adaptive cardinality with an EXPLICIT capacity error.

    This does not guarantee recall: poorly calibrated neural scores can be
    wrong. When many scores exceed the ceiling we refuse to silently trim
    predicted-active role candidates. The two-role product can still grow
    quadratically in dense worlds, so this is not a universal O(N) solution.
    """
    if max_per_role<min_per_role or min_per_role<1:
        raise ValueError('Invalid proposal capacity')
    q=role_query(world,action)
    dev=next(retriever.parameters()).device
    retriever.eval()
    with torch.no_grad():
        inp=RoleQuery(q.features.to(dev),q.relevant.to(dev),q.fact_mask.to(dev),q.entities)
        logits=retriever(inp).cpu()
    selected=[]
    for role in range(2):
        ranked=sorted(range(len(q.entities)),key=lambda i:(-float(logits[role,i]),q.entities[i]))
        positive=[i for i in ranked if float(logits[role,i])>=score_threshold]
        if len(positive)>max_per_role:
            raise ValueError('Learned role proposals exceed capacity; increase max_per_role or reject world')
        keep=ranked[:max(min_per_role,len(positive))]
        selected.append(tuple(q.entities[i] for i in keep))
    return selected,logits
