"""TWM 3.8: bounded active diagnosis of TWO independently controlled contexts.

This is not a general causal world simulator. Observation-to-feature conversion
uses measured transitions ONLY; truth tables describe the BOUNDED hypothesis
space for proposed experiments, never the observed results.
"""
from __future__ import annotations
from dataclasses import dataclass
from itertools import product
import math
import torch
from torch import nn
from twm.schema import Atom
from twm_v34.induce import Observation, _validate

MODES=tuple(product((False,True),repeat=3)) # A, C1, C2
FORMULAS={
 'A':lambda a,b,c:a,
 'B':lambda a,b,c:b,
 'C':lambda a,b,c:c,
 'A_and_B':lambda a,b,c:a and b,
 'A_and_C':lambda a,b,c:a and c,
 'B_and_C':lambda a,b,c:b and c,
 'all_three':lambda a,b,c:a and b and c,
 'A_or_B':lambda a,b,c:a or b,
 'A_or_C':lambda a,b,c:a or c,
 'B_or_C':lambda a,b,c:b or c,
 'any_three':lambda a,b,c:a or b or c,
 'AB_or_C':lambda a,b,c:(a and b) or c,
 'AC_or_B':lambda a,b,c:(a and c) or b,
 'BC_or_A':lambda a,b,c:(b and c) or a,
 'A_and_BorC':lambda a,b,c:a and (b or c),
 'B_and_AorC':lambda a,b,c:b and (a or c),
 'C_and_AorB':lambda a,b,c:c and (a or b),
}
HYPOTHESES=tuple(FORMULAS)
TABLE=tuple(tuple(int(f(*mode)) for mode in MODES) for f in FORMULAS.values())
assert len(set(TABLE))==len(TABLE)
assert all(row[0]==0 and row[-1]==1 for row in TABLE)
FEATURE_DIM=24


def _context_presence(o:Observation, name:str)->bool:
    """Predicate must be world-unique; values read ONLY from observed state.

    Context predicates are metadata supplied by the experimenter, not a label
    that contains the true hypothesis or the next state's answer.
    """
    present=[atom for atom in o.before.facts if atom.pred==name]
    if len(present)>1:raise ValueError('Ambiguous context marker: '+name)
    return bool(present)


def _changed(o:Observation):
    # Unlike twm_v34._delta, preserve effects on NON-action objects.
    adds=o.after.facts-o.before.facts
    removes=o.before.facts-o.after.facts
    return {('add',a) for a in adds}|{('remove',a) for a in removes}

@dataclass(frozen=True)
class Evidence:
    templates:tuple
    features:torch.Tensor
    counts:tuple # effects x 8 x (changed,total)


def extract(observations, context_predicates):
    obs=tuple(observations)
    _validate(obs)
    if len(context_predicates)!=2 or len(set(context_predicates))!=2:
        raise ValueError('Supply two distinct named observable context predicates')
    deltas=tuple(_changed(o) for o in obs)
    templates=tuple(sorted(set().union(*deltas)))
    counts=[];features=[]
    for templ in templates:
        c=[[0,0] for _ in MODES]
        for o,changes in zip(obs,deltas):
            mode=(bool(o.attempted), *(_context_presence(o,p) for p in context_predicates))
            ix=MODES.index(mode)
            c[ix][1]+=1
            if templ in changes:c[ix][0]+=1
        features.append([(p+1)/(n+2) for p,n in c]+
                        [float(n>0) for _,n in c]+
                        [min(n,6)/6 for _,n in c])
        counts.append(tuple(tuple(x) for x in c))
    return Evidence(templates,torch.tensor(features,dtype=torch.float32).reshape(-1,FEATURE_DIM),tuple(counts))


class MultiFactorNet(nn.Module):
    def __init__(self,width=96):
        super().__init__();self.width=width
        self.net=nn.Sequential(nn.Linear(FEATURE_DIM,width),nn.GELU(),
           nn.Linear(width,width),nn.GELU(),nn.Linear(width,len(HYPOTHESES)))
    def forward(self,x):return self.net(x)


def neural_infer(obs,ctx,model):
    ev=extract(obs,ctx)
    model.eval()
    with torch.no_grad():
        ps=model(ev.features).softmax(-1).cpu().tolist()
    return ev,ps


def symbolic_infer(obs,ctx,noise=0.02):
    """Exact Bayesian control over the SAME fixed hypothesis space."""
    ev=extract(obs,ctx); out=[]
    for cnt in ev.counts:
        logs=[]
        for row in TABLE:
            l=0.
            for i,(p,n) in enumerate(cnt):
                chance=(1-noise) if row[i] else noise
                l+=p*math.log(chance)+(n-p)*math.log1p(-chance)
            logs.append(l)
        peak=max(logs);es=[math.exp(x-peak) for x in logs];s=sum(es)
        out.append([x/s for x in es])
    return ev,out


def h2(p):
    p=max(1e-9,min(1-1e-9,float(p)))
    return -p*math.log2(p)-(1-p)*math.log2(1-p)


def propose_probe(posteriors,allowed=None,exclude=(),costs=None):
    """Neural posterior + symbolic *planning* grammar (not a semantic oracle).

    No evaluation environment, ground truth mechanism or transition is read.
    """
    if allowed is None:allowed=MODES
    allowed=tuple(m for m in allowed if m not in set(exclude))
    if not allowed or not posteriors:return None,{}
    costs={} if costs is None else costs
    scores={}
    for mode in allowed:
        if mode not in MODES:raise ValueError('Unknown intervention mode')
        index=MODES.index(mode)
        total=0.
        for ps in posteriors:
            p=sum(float(ps[j])*TABLE[j][index] for j in range(len(TABLE)))
            total+=h2(p)
        scores[mode]=total/max(1e-6,float(costs.get(mode,1)))
    best=max(scores,key=lambda mode:(scores[mode], tuple(int(v) for v in mode)))
    return best,scores


def classifications(posteriors,min_confidence=.65):
    labels=[]
    for ps in posteriors:
        ix=max(range(len(ps)),key=lambda j:ps[j]);confidence=float(ps[ix])
        labels.append((HYPOTHESES[ix] if confidence>=min_confidence else 'undetermined',confidence))
    return labels


def save(model,path):
    torch.save({'format':'twm_v38_two_contexts_v1','width':model.width,
                'state':model.state_dict()},path)


def load(path):
    state=torch.load(path,map_location='cpu',weights_only=True)
    if state['format']!='twm_v38_two_contexts_v1':raise ValueError('Bad v3.8 weights')
    model=MultiFactorNet(state['width'])
    model.load_state_dict(state['state'])
    return model.eval()


def hypothesis_fit(evidence:Evidence):
    """Observed mismatch fraction to nearest *declared* hypothesis per effect.

    A diagnostic for out-of-grammar mechanisms, NOT a solver that constructs
    transitions or supplies true labels. Noise can also increase this score.
    """
    results={}
    for templ,counts in zip(evidence.templates,evidence.counts):
        n=sum(t for _,t in counts)
        disagreement=min(sum((t-p) if row[i] else p for i,(p,t) in enumerate(counts))
                         for row in TABLE)
        results[templ]=disagreement/max(1,n)
    return results
