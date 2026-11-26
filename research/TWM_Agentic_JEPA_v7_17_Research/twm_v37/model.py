"""Neural classification of how an observed effect depends on action and context.

The FOUR possible mechanisms are an EXPLICIT, LIMITED hypothesis grammar.
The environment outcome is never simulated here. Only actually observed
(before, after) changes enter the neural model. Candidate effects must have
appeared in at least one demonstration. See V37_LOCAL_DEVELOPMENT.md.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from torch import nn
from twm.schema import Atom
from twm_v34.induce import Observation, _delta, _validate

# Classes: action-only, context-only, conjunction, disjunction. They all look
# identical under purely confounded passive samples (A=C).
MECHANISMS = ('action', 'context', 'and', 'or')
# Rows of a deterministic HYPOTHESIS table: (action, context) => predicted change.
# Only used to choose discriminating PROBES; NEVER used to provide observed next states.
TRUTH_TABLE = (
    (0, 0, 1, 1),  # (0,0) (0,1) (1,0) (1,1) for action-only
    (0, 1, 0, 1),  # context-only
    (0, 0, 0, 1),  # A AND C
    (0, 1, 1, 1),  # A OR C
)
MODES = ((False,False),(False,True),(True,False),(True,True))
FEATURE_DIM=12


def observed_context(observation:Observation, context_predicate:str):
    """Read an OBSERVED context fact, not an evaluator's hidden context label."""
    if not observation.action.args:
        raise ValueError('Expected action participants')
    return Atom(context_predicate, (observation.action.args[0],)) in observation.before.facts


def change_templates(observation:Observation):
    adds,removes=_delta(observation)
    return {('add',atom) for atom in adds}|{('remove',atom) for atom in removes}


@dataclass(frozen=True)
class ContrastEvidence:
    templates:tuple
    features:torch.Tensor
    counts:tuple  # shape [M,4] pairs (changed, total) - for diagnostics


def extract(observations,context_predicate:str):
    obs=tuple(observations)
    _validate(obs)  # checks action signature and requires a successful intervention
    if not context_predicate:
        raise ValueError('The manipulated, observable context marker is required')
    deltas=[change_templates(o) for o in obs]
    pool=tuple(sorted(set().union(*deltas)))
    out=[];all_counts=[]
    for templ in pool:
        count=[[0,0] for _ in MODES]
        for o,changes in zip(obs,deltas):
            ix=MODES.index((bool(o.attempted),observed_context(o,context_predicate)))
            count[ix][1]+=1
            if templ in changes:count[ix][0]+=1
        # Network reads only externally supplied observed statistics.
        rates=[(p+1)/(n+2) for p,n in count]
        seen=[float(n>0) for _,n in count]
        quantity=[min(n,8)/8 for _,n in count]
        out.append(rates+seen+quantity)
        all_counts.append(tuple(tuple(v) for v in count))
    features=torch.tensor(out,dtype=torch.float32).reshape(-1,FEATURE_DIM)
    return ContrastEvidence(pool,features,tuple(all_counts))


class ContrastMechanismNet(nn.Module):
    """Shared neural classifier; parameter count independent of #effects."""
    def __init__(self,width:int=48):
        super().__init__();self.width=width
        self.net=nn.Sequential(nn.Linear(FEATURE_DIM,width),nn.Tanh(),
                nn.Linear(width,width),nn.Tanh(),nn.Linear(width,4))
    def forward(self,x):return self.net(x)


def infer(observations,context_predicate,model):
    evidence=extract(observations,context_predicate)
    model.eval()
    with torch.no_grad():
        prob=model(evidence.features).softmax(dim=-1).cpu().tolist()
    return evidence,prob


def entropy_binary(p):
    p=max(1e-12,min(1-1e-12,float(p)))
    return -p*math.log2(p)-(1-p)*math.log2(1-p)


def select_probe(posteriors,allowed=MODES,costs=None):
    """Information-gain probe choice based on NEURAL posteriors.

    Under deterministic limited hypotheses, expected information gain equals
    entropy of the binary observation predicted by those hypotheses.
    This is mathematical planning, NOT a learned neural policy.
    """
    if not posteriors:return None,{}
    if not allowed:return None,{}
    if costs is None:costs={}
    scores={}
    for mode in allowed:
        if mode not in MODES:raise ValueError("Invalid experiment mode")
        idx=MODES.index(mode)
        gains=[]
        for probs in posteriors:
            p_change=sum(float(probs[j])*TRUTH_TABLE[j][idx] for j in range(4))
            gains.append(entropy_binary(p_change))
        # Information gain per unit cost, declared explicitly.
        scores[mode]=sum(gains)/max(1e-6,float(costs.get(mode,1)))
    best=max(scores, key=lambda mode:(scores[mode],mode[0],not mode[1]))
    return best,scores


def save(model,path):
    torch.save({'format':'twm_v37_neural_contrast_v1','width':model.width,
                'state':model.state_dict()},path)


def load(path):
    state=torch.load(path,map_location='cpu',weights_only=True)
    if state.get('format')!='twm_v37_neural_contrast_v1':
        raise ValueError('Invalid v3.7 checkpoint')
    net=ContrastMechanismNet(state['width'])
    net.load_state_dict(state['state'])
    return net.eval()


def symbolic_infer(observations,context_predicate,noise=0.015):
    """Strong non-neural Bayes baseline over the SAME four hypotheses.

    Uses only observation counts; no hidden world truth. Noise avoids zeroing
    all hypotheses after a noisy record.
    """
    evidence=extract(observations,context_predicate)
    posterior=[]
    for counts in evidence.counts:
        logps=[]
        for row in TRUTH_TABLE:
            logp=0.
            for ix,(pos,n) in enumerate(counts):
                p=1-noise if row[ix] else noise
                logp+=pos*math.log(p)+(n-pos)*math.log1p(-p)
            logps.append(logp)
        m=max(logps);exps=[math.exp(x-m) for x in logps];z=sum(exps)
        posterior.append([x/z for x in exps])
    return evidence,posterior


def decisions(evidence,posteriors,min_confidence=.7):
    result={}
    for templ,prob in zip(evidence.templates,posteriors):
        best=max(range(4),key=lambda j:prob[j])
        result[templ]=(MECHANISMS[best] if prob[best]>=min_confidence else 'undetermined',
                       float(prob[best]))
    return result
