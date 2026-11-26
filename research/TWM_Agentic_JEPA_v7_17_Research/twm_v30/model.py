"""Rule-conditioned *neural* transition for structured TWM worlds.

Only representation-level grounding of named action variables, candidate
construction from user-supplied effects, and application of *predicted* edits
are procedural. Whether a condition holds and which edits to perform are
neural decisions. No oracle, training data generation or symbolic baseline is
used at inference. This intentionally does not infer unspecified effects.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import torch
from torch import nn
from torch.nn import functional as F
from twm.schema import World, Action, Atom, bind_pattern, candidate_atoms

MAX_ARITY=4
PAIR_DIM=2+2*MAX_ARITY


def pair_features(query: Atom, fact: Atom):
    # Equality, role and arity are observational representation features.
    # This function does not decide existence of a condition in the world.
    out=[float(query.pred==fact.pred),float(len(query.args)==len(fact.args))]
    for j in range(MAX_ARITY):
        both=j<len(query.args) and j<len(fact.args)
        out.extend([float(both),float(both and query.args[j]==fact.args[j])])
    return out


def rows_features(queries, facts):
    return [[pair_features(q,f) for f in facts] for q in queries]


def example_features(world:World, action:Action):
    rule=world.rules.get(action.name)
    has_rule=rule is not None and len(rule.params)==len(action.args)
    if has_rule:
        conditions=[bind_pattern(x,rule,action) for x in rule.conditions]
        plus=[bind_pattern(x,rule,action) for x in rule.additions]
        minus=[bind_pattern(x,rule,action) for x in rule.removals]
    else: conditions,plus,minus=[],[],[]
    facts=sorted(world.facts)
    candidates=candidate_atoms(world,action)
    return dict(conds=rows_features(conditions,facts),
                additions=rows_features(candidates,plus),
                removals=rows_features(candidates,minus),
                present=rows_features(candidates,facts),
                has_rule=float(has_rule),
                candidates=candidates,condition_count=len(conditions))


def _dense_groups(examples, name, num_queries, max_facts, device):
    b=len(examples)
    v=torch.zeros((b,num_queries,max_facts,PAIR_DIM),dtype=torch.float32,device=device)
    mask=torch.zeros((b,num_queries,max_facts),dtype=torch.bool,device=device)
    for i,e in enumerate(examples):
        for j,row in enumerate(e[name]):
            if row:
                t=torch.tensor(row,dtype=torch.float32,device=device)
                v[i,j,:len(row),:]=t
                mask[i,j,:len(row)]=True
    return v,mask


def collate(examples, device='cpu'):
    """Batch padding is bookkeeping; no condition truth or effect is computed."""
    b=len(examples)
    max_conditions=max(1,max(x['condition_count'] for x in examples))
    max_candidates=max(1,max(len(x['candidates']) for x in examples))
    fields={}
    for name,nq in [('conds',max_conditions),('present',max_candidates),
                    ('additions',max_candidates),('removals',max_candidates)]:
        m=max(1,max((len(row) for e in examples for row in e[name]),default=0))
        fields[name]=_dense_groups(examples,name,nq,m,device)
    fields['cond_mask']=torch.tensor(
        [[j<e['condition_count'] for j in range(max_conditions)] for e in examples],
        device=device,dtype=torch.bool)
    fields['candidate_mask']=torch.tensor(
        [[j<len(e['candidates']) for j in range(max_candidates)] for e in examples],
        device=device,dtype=torch.bool)
    fields['has_rule']=torch.tensor([e['has_rule'] for e in examples],device=device)
    fields['condition_count']=torch.tensor([e['condition_count'] for e in examples],device=device)
    return fields


class RuleConditionedTransition(nn.Module):
    """Size-invariant neural grounding + rule-conditioned sparse edits.

    Entity and predicate strings only appear through equality features, giving
    exact invariance under consistent renaming. A trainable MLP decides how to
    interpret those features. It is deliberately *not* universal semantics.
    """
    def __init__(self,dim=32):
        super().__init__()
        self.matcher=nn.Sequential(nn.Linear(PAIR_DIM,dim),nn.GELU(),
                                   nn.Linear(dim,dim),nn.GELU(),nn.Linear(dim,1))
        self.validity=nn.Sequential(nn.Linear(5,dim),nn.GELU(),nn.Linear(dim,1))
        self.edit=nn.Sequential(nn.Linear(5,dim),nn.GELU(),
                                nn.Linear(dim,dim),nn.GELU(),nn.Linear(dim,3))

    def evidence(self,packed):
        x,mask=packed
        logits=self.matcher(x).squeeze(-1)
        masked=logits.masked_fill(~mask,-1e5)
        # A neural OR over candidate facts. Empty sets have zero evidence.
        result=torch.sigmoid(masked.amax(dim=-1))
        return torch.where(mask.any(-1),result,torch.zeros_like(result))

    def forward(self,batch):
        ce=self.evidence(batch['conds'])
        cm=batch['cond_mask']
        # Empty rule-condition set is vacuously true, missing rule is not.
        ce=torch.where(cm,ce,torch.ones_like(ce))
        min_ev=ce.amin(dim=-1)
        avg_ev=ce.sum(-1).sub((~cm).sum(-1)).div(cm.sum(-1).clamp(min=1))
        avg_ev=torch.where(cm.any(-1),avg_ev,torch.ones_like(avg_ev))
        # Product decreases with number of unfulfilled preconditions.
        product=ce.prod(-1)
        cnt=batch['condition_count'].float()
        basic=torch.stack([min_ev,avg_ev,product,batch['has_rule'],cnt/8.],dim=-1)
        valid_logit=self.validity(basic).squeeze(-1)
        pres=self.evidence(batch['present'])
        add=self.evidence(batch['additions'])
        dele=self.evidence(batch['removals'])
        n=batch['candidate_mask'].size(1)
        inputs=torch.stack([pres,add,dele,
                            torch.sigmoid(valid_logit).unsqueeze(-1).expand(-1,n),
                            batch['has_rule'].unsqueeze(-1).expand(-1,n)],dim=-1)
        edit_logits=self.edit(inputs)
        return dict(validity=valid_logit,edit_logits=edit_logits,
                    candidate_mask=batch['candidate_mask'],
                    condition_evidence=ce,edit_evidence=inputs,
                    condition_pair_stats=basic)


@dataclass
class Prediction:
    state:World
    valid:bool
    probability:float
    additions:frozenset
    removals:frozenset


@torch.no_grad()
def predict(model:RuleConditionedTransition,world:World,action:Action,
            threshold=.5):
    model.eval()
    features=example_features(world,action)
    batch=collate([features],device=next(model.parameters()).device)
    out=model(batch)
    p=torch.sigmoid(out['validity'][0]).item()
    if p<threshold:
        return Prediction(world.copy(),False,p,frozenset(),frozenset())
    state=set(world.facts)
    edits=out['edit_logits'][0,:len(features['candidates'])].argmax(-1).tolist()
    adds=set();removes=set()
    for a,c in zip(features['candidates'],edits):
        if c==1:
            state.add(a);adds.add(a)
        elif c==2:
            state.discard(a);removes.add(a)
    return Prediction(world.with_facts(state),True,p,frozenset(adds),frozenset(removes))


def load(path='checkpoints/twm_v30_rules.pt'):
    data=torch.load(path,map_location='cpu',weights_only=True)
    if data.get('format')!='twm_v30_rule_conditioned_v1':
        raise ValueError('Unknown v3.0 format')
    model=RuleConditionedTransition(dim=data['dim'])
    model.load_state_dict(data['model'])
    return model.eval()
