"""Learned v3.2 *evidence arbitration*, not an inferred completeness oracle.

Public input only: current World, action, and source action/control observations.
No training labels, target next state, simulator or benchmark module at inference.

This is a small supervised classifier for an intentionally narrow epistemic
question: do the available source interventions justify attempting the optional
observational branch? It is NOT a proof that an explicit rule is complete.
"""
from __future__ import annotations
from collections import defaultdict
from pathlib import Path
from typing import Sequence
import torch
from torch import nn
from twm.schema import World, Action
from twm_v27.model import Observation

MERGE, RULE_ONLY, ABSTAIN = 0, 1, 2
ACTIONS = ('merge', 'rule_only_provisional', 'abstain')
N_FEATURES = 16


def _role_unary(world: World, action: Action):
    """Role-relative predicate signatures: names may be arbitrarily renamed.

    Only exact observed predicate equality is encoded; no inferred meaning of
    a context label and no lookup of labels into transition truth.
    """
    return [frozenset(a.pred for a in world.facts if a.args == (arg,))
            for arg in action.args]


def _changed_signature(obs: Observation):
    return frozenset((op, a.pred, len(a.args))
                     for op, atoms in (('add', obs.after.facts-obs.before.facts),
                                       ('del', obs.before.facts-obs.after.facts))
                     for a in atoms)


def evidence_features(world: World, action: Action,
                      observations: Sequence[Observation]) -> torch.Tensor:
    """Fixed-width observable summary; contains NO outcome or completeness label.

    Counts/ratios are permutation invariant over observations and object names.
    Signatures from the pre/post intersection suppress effects as role markers.
    """
    obs=tuple(observations)
    if any(o.action.name!=action.name or len(o.action.args)!=len(action.args)
           for o in obs):
        raise ValueError('evidence action name/arity mismatch')
    target=_role_unary(world,action)
    scores=[]; coverage=[]; matched=[]
    for o in obs:
        before=_role_unary(o.before,o.action)
        after=_role_unary(o.after,o.action)
        sig=[x&y for x,y in zip(before,after)]
        per=[]; cov=[]
        for src,dst in zip(sig,target):
            n=len(src&dst)
            per.append(n/max(1,len(src)))
            cov.append(n/max(1,len(dst)))
        scores.append(sum(per)/max(len(per),1))
        coverage.append(sum(cov)/max(len(cov),1))
        matched.append(float(any(a&b for a,b in zip(sig,target))))
    a=[o for o in obs if o.performed]
    c=[o for o in obs if not o.performed]
    changes=[_changed_signature(o) for o in obs]
    a_count=sum(len(_changed_signature(o)) for o in a)/max(1,len(a))
    c_count=sum(len(_changed_signature(o)) for o in c)/max(1,len(c))
    by_group=defaultdict(set)
    for o in obs:
        if o.group_id is not None:
            by_group[o.group_id].add(bool(o.performed))
    num_pairs=sum(len(g)==2 for g in by_group.values())
    changed_acted=[_changed_signature(o) for o in a]
    overlap=[]
    for j in range(len(changed_acted)):
        for k in range(j):
            union=changed_acted[j]|changed_acted[k]
            overlap.append(len(changed_acted[j]&changed_acted[k])/max(1,len(union)))
    av=lambda v:sum(v)/max(1,len(v))
    # Exactly 16 numeric, permutation-invariant visible attributes.
    vec=[av(scores), min(scores,default=0.), max(scores,default=0.),
         av(coverage), av(matched),
         float(bool(a)),float(bool(c)),
         min(len(a),8)/8, min(len(c),8)/8,
         min(num_pairs,8)/8,
         min(a_count,12)/12,min(c_count,12)/12,
         av(overlap),
         float(any(len(v)>0 for v in changed_acted)),
         min(len(world.facts),100)/100,
         min(len(action.args),4)/4]
    assert len(vec)==N_FEATURES
    return torch.tensor(vec,dtype=torch.float32)


class EvidenceGate(nn.Module):
    def __init__(self,dim=48):
        super().__init__()
        self.dim=dim
        self.net=nn.Sequential(nn.Linear(N_FEATURES,dim),nn.GELU(),
                               nn.Linear(dim,dim),nn.GELU(),nn.Linear(dim,3))

    def forward(self,x):
        return self.net(x)

    @torch.no_grad()
    def decide(self, world:World, action:Action,
               observations:Sequence[Observation],confidence=.75):
        if not observations or not any(o.performed for o in observations) or not any(not o.performed for o in observations):
            return ABSTAIN,(0.,0.,1.),evidence_features(world,action,observations).tolist()
        feat=evidence_features(world,action,observations)
        probs=self(feat.unsqueeze(0)).softmax(-1)[0].tolist()
        index=max(range(3),key=lambda x:probs[x])
        if probs[index]<confidence:
            index=ABSTAIN
        return index,tuple(float(x) for x in probs),feat.tolist()


def load(path='checkpoints/twm_v32_gate.pt')->EvidenceGate:
    payload=torch.load(path,weights_only=True,map_location='cpu')
    if payload.get('version')!='v32_evidence_gate_1':
        raise ValueError('Unexpected gate checkpoint format')
    g=EvidenceGate(payload['dim']);g.load_state_dict(payload['state_dict'])
    return g.eval()
