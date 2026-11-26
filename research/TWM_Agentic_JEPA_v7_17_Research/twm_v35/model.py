"""Neural, permutation-invariant scoring of *sets* of observed guards/effects.

The candidate rule *syntax* comes from the observation-only proposer of v3.4.
Each hypothesized condition/effect is scored with shared trainable weights,
then contributions are summed, so adding a third/fourth effect does not alter
input dimensions or require a fixed effect-count embedding.

No transition oracle is used here. Set matching is evidence featurization,
NOT a hidden source of correct future state.
"""
from __future__ import annotations
from dataclasses import dataclass
import torch
from torch import nn
from twm_v34.induce import Observation, Rule, _validate, propose, _candidate_key, _facts_as_templates, _delta

GUARD_DIM=4
EFFECT_DIM=6
GLOBAL_DIM=6

@dataclass
class FeatureBatch:
    guards: torch.Tensor  # [N, max_guards, GUARD_DIM]
    effects: torch.Tensor  # [N, max_effects, EFFECT_DIM]
    globals: torch.Tensor  # [N, GLOBAL_DIM]
    guard_mask: torch.Tensor  # [N, max_guards]
    effect_mask: torch.Tensor # [N, max_effects]
    candidates: list[Rule]

    def to(self,device):
        return FeatureBatch(self.guards.to(device),self.effects.to(device),
                            self.globals.to(device),self.guard_mask.to(device),
                            self.effect_mask.to(device),self.candidates)


def encode(observations, candidates=None, max_effects=5, max_pool=6):
    obs=tuple(observations)
    _validate(obs)
    rules=candidates if candidates is not None else propose(obs,max_conditions=2,
                                                      max_effects=max_effects,max_pool=max_pool)
    successes=[]; failures=[]; controls=[]
    for o in obs:
        b=_facts_as_templates(o.before.facts,o.action)
        a,r=_delta(o)
        record=(b,{('add',v) for v in a}|{('remove',v) for v in r})
        (successes if o.attempted and o.succeeded else
         failures if o.attempted else controls).append(record)
    ns=max(1,len(successes)); nf=max(1,len(failures));nc=max(1,len(controls))
    cond_stats={};effect_stats={}
    for r in rules:
        for atom in r.conditions:
            if atom not in cond_stats:
                cond_stats[atom]=[
                    sum(atom in b for b,_ in successes)/ns,
                    sum(atom in b for b,_ in failures)/nf,
                    sum(atom in b for b,_ in controls)/nc,
                    min(len(atom.args),4)/4]
        for mode,atoms in [('add',r.additions),('remove',r.removals)]:
            for atom in atoms:
                key=(mode,atom)
                if key not in effect_stats:
                    effect_stats[key]=[
                        sum(key in d for _,d in successes)/ns,
                        sum(key in d for _,d in failures)/nf,
                        sum(key in d for _,d in controls)/nc,
                        float(mode=='add'), min(len(atom.args),4)/4,
                        sum(atom in b for b,_ in successes)/ns]
    all_conds=[]; all_effects=[]; all_global=[];cmask=[];emask=[]
    observed_count=sum(len(d) for _,d in successes)
    for r in rules:
        c=[cond_stats[a] for a in r.conditions]
        eff_keys=[('add',a) for a in r.additions]+[('remove',a) for a in r.removals]
        e=[effect_stats[a] for a in eff_keys]
        want=set(eff_keys)
        tp=sum(all(a in b for a in r.conditions) for b,_ in successes)/ns
        fp=sum(all(a in b for a in r.conditions) for b,_ in failures)/nf
        missing=sum(len(want-d) for _,d in successes)/max(1,len(want)*ns)
        unexplained=sum(len(d-want) for _,d in successes)/max(1,observed_count)
        # Counts are *not* features: the shared networks can extrapolate to 4 effects.
        all_global.append([tp,fp,missing,unexplained,
                           min(len(successes),8)/8.,min(len(controls),8)/8.])
        all_conds.append(c);all_effects.append(e)
    ncand=len(rules)
    ncond=max(1,max((len(a) for a in all_conds),default=0))
    neff=max(1,max((len(a) for a in all_effects),default=0))
    C=torch.zeros(ncand,ncond,GUARD_DIM);E=torch.zeros(ncand,neff,EFFECT_DIM)
    CM=torch.zeros(ncand,ncond,dtype=torch.bool);EM=torch.zeros(ncand,neff,dtype=torch.bool)
    for j,(c,e) in enumerate(zip(all_conds,all_effects)):
        if c:C[j,:len(c)]=torch.tensor(c);CM[j,:len(c)]=True
        if e:E[j,:len(e)]=torch.tensor(e);EM[j,:len(e)]=True
    return FeatureBatch(C,E,torch.tensor(all_global,dtype=torch.float32),CM,EM,list(rules))


class SetEvidenceRanker(nn.Module):
    def __init__(self,width=32):
        super().__init__()
        self.width=width
        self.guard_net=nn.Sequential(nn.Linear(GUARD_DIM,width),nn.Tanh(),
                                     nn.Linear(width,1))
        self.effect_net=nn.Sequential(nn.Linear(EFFECT_DIM,width),nn.Tanh(),
                                      nn.Linear(width,1))
        self.global_net=nn.Sequential(nn.Linear(GLOBAL_DIM,width),nn.Tanh(),
                                      nn.Linear(width,1))
        self.global_scale=nn.Parameter(torch.tensor(1.))

    def forward(self,batch:FeatureBatch):
        c=self.guard_net(batch.guards).squeeze(-1)
        e=self.effect_net(batch.effects).squeeze(-1)
        c=(c*batch.guard_mask).sum(1)
        e=(e*batch.effect_mask).sum(1)
        g=self.global_net(batch.globals).squeeze(-1)
        return c+e+self.global_scale*g


def predict_hypotheses(observations,ranker,top_k=5,max_effects=5,max_pool=6):
    batch=encode(observations,max_effects=max_effects,max_pool=max_pool)
    ranker.eval()
    with torch.no_grad(): scores=ranker(batch).tolist()
    ranked=sorted(zip(scores,batch.candidates),key=lambda item:(-item[0],_candidate_key(item[1])))
    return ranked[:top_k],len(ranked)


def save(model,path):
    torch.save({'format':'twm_v35_set_evidence_v1','width':model.width,
                'state':model.state_dict()},path)


def load(path):
    state=torch.load(path,map_location='cpu',weights_only=True)
    if state['format']!='twm_v35_set_evidence_v1':raise ValueError('Unknown checkpoint')
    mdl=SetEvidenceRanker(state['width']);mdl.load_state_dict(state['state'])
    return mdl.eval()
