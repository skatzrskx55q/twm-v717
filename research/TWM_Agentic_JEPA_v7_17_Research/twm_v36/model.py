"""Effect-set inference without enumerating effect subsets or a preset set length.

Neural `EffectEvidenceNet` predicts whether an *observed* template is a causal
change. Features are statistics of supplied demonstrations, not the hidden rule.
An independent frozen v3.5 ranker chooses positive preconditions among a small
set of observed guard combinations. No transition/oracle invoked by inference.

Restrictions: templates restricted to action arguments and observed deltas;
observationally equivalent causal and confounded mechanisms cannot be separated.
"""
from __future__ import annotations
from dataclasses import dataclass
from itertools import combinations
import torch
from torch import nn
from twm.schema import Rule
from twm_v34.induce import (_validate, _facts_as_templates, _delta,
    _candidate_key)
from twm_v35.model import encode as encode_v35

FEATURE_DIM = 10
GUARD_FEATURE_DIM = 8

@dataclass
class Evidence:
    templates: tuple  # (direction, lifted Atom)
    features: torch.Tensor  # [M, 10]


def effects_evidence(observations):
    """Gather all witnessed template deltas, without top-K truncation."""
    obs = tuple(observations)
    _validate(obs)
    success = [o for o in obs if o.attempted and o.succeeded]
    failure = [o for o in obs if o.attempted and not o.succeeded]
    control = [o for o in obs if not o.attempted]
    def delta(o):
        add,rem = _delta(o)
        return {('add',x) for x in add}|{('remove',x) for x in rem}
    ss = [delta(x) for x in success]
    fs = [delta(x) for x in failure]
    cs = [delta(x) for x in control]
    # Never includes hidden rule/predicate vocabulary supplied by a generator.
    pool = tuple(sorted(set().union(*(ss or [set()]))))
    ns,nf,nc = len(ss),len(fs),len(cs)
    features=[]
    for mode,atom in pool:
        s=sum((mode,atom) in d for d in ss)
        f=sum((mode,atom) in d for d in fs)
        c=sum((mode,atom) in d for d in cs)
        previous=sum(atom in _facts_as_templates(o.before.facts,o.action)
                     for o in success)
        # Designed to be independent of object IDs / predicate spelling.
        features.append((s/ns, f/max(1,nf), c/max(1,nc),
                 float(mode=='add'), min(len(atom.args),4)/4,
                 previous/ns, min(ns,8)/8, min(nc,8)/8,
                 (s+1)/(ns+2), # Laplace smoothing improves small-sample decisions
                 1.0 if ns and s==ns else 0.0))
    x=torch.tensor(features,dtype=torch.float32).reshape(-1,FEATURE_DIM)
    return Evidence(pool,x)


class EffectEvidenceNet(nn.Module):
    def __init__(self,width=32):
        super().__init__()
        self.width=width
        self.net=nn.Sequential(nn.Linear(FEATURE_DIM,width),nn.Tanh(),
                   nn.Linear(width,width),nn.Tanh(),nn.Linear(width,1))
    def forward(self,features):
        return self.net(features).squeeze(-1)



def guards_evidence(observations):
    """Independent candidates from *visible* pre-action facts, without
    enumerating combinations or assuming a fixed number of preconditions."""
    obs=tuple(observations);_validate(obs)
    successes=[o for o in obs if o.attempted and o.succeeded]
    failures=[o for o in obs if o.attempted and not o.succeeded]
    controls=[o for o in obs if not o.attempted]
    pool=tuple(sorted(set().union(*(_facts_as_templates(o.before.facts,o.action)
                                  for o in successes))))
    ns,nf,nc=len(successes),len(failures),len(controls)
    feats=[]
    for atom in pool:
        s=sum(atom in _facts_as_templates(o.before.facts,o.action) for o in successes)
        f=sum(atom in _facts_as_templates(o.before.facts,o.action) for o in failures)
        c=sum(atom in _facts_as_templates(o.before.facts,o.action) for o in controls)
        feats.append((s/ns, f/max(nf,1), c/max(nc,1),
                      min(len(atom.args),4)/4,
                      min(ns,8)/8,min(nf,8)/8,
                      (s+1)/(ns+2), 1.0 if s==ns else 0.0))
    return Evidence(pool,torch.tensor(feats,dtype=torch.float32).reshape(-1,GUARD_FEATURE_DIM))


class GuardEvidenceNet(nn.Module):
    def __init__(self,width=32):
        super().__init__();self.width=width
        self.net=nn.Sequential(nn.Linear(GUARD_FEATURE_DIM,width),nn.Tanh(),
                   nn.Linear(width,width),nn.Tanh(),nn.Linear(width,1))
    def forward(self,features):
        return self.net(features).squeeze(-1)


def save_guard(model,path):
    torch.save({'format':'twm_v36_guard_binary_v1','width':model.width,
                'state':model.state_dict()},path)


def load_guard(path):
    state=torch.load(path,map_location='cpu',weights_only=True)
    if state['format']!='twm_v36_guard_binary_v1':raise ValueError('Bad guard checkpoint')
    model=GuardEvidenceNet(state['width']);model.load_state_dict(state['state'])
    return model.eval()

def learned_effects(observations, model, threshold=.5):
    evidence=effects_evidence(observations)
    model.eval()
    with torch.no_grad():
        probabilities=torch.sigmoid(model(evidence.features)).tolist()
    selected=[templ for templ,p in zip(evidence.templates,probabilities) if p>=threshold]
    return selected,list(zip(evidence.templates,probabilities))


def conditions_from_observations(observations, limit=8):
    """Generate positive guards solely from observed facts, at most two per rule.

    It is a finite syntactic combinator (not a learned generator).
    """
    successes=[o for o in observations if o.attempted and o.succeeded]
    failed=[o for o in observations if o.attempted and not o.succeeded]
    if not successes:return [()]
    pool=set().union(*(_facts_as_templates(o.before.facts,o.action) for o in successes))
    scores=[]
    for atom in pool:
        ps=sum(atom in _facts_as_templates(o.before.facts,o.action) for o in successes)/len(successes)
        pf=sum(atom in _facts_as_templates(o.before.facts,o.action) for o in failed)/max(1,len(failed))
        scores.append((ps-pf,ps,atom))
    scores=sorted(scores,key=lambda x:(-x[0],-x[1],x[2]))[:limit]
    atoms=[x[2] for x in scores]
    return [()] + [(x,) for x in atoms] + list(combinations(atoms,2))


@dataclass
class Discovery:
    status: str
    rule: Rule | None
    effect_probabilities: list
    proposed_effect_count: int
    guard_candidates: int


def induce(observations,effect_net,guard_ranker=None,threshold=.5,
           guard_limit=8,minimum_margin=0.0,guard_threshold=.5):
    """Factorized discovery. A small numerical abstention margin is optional.

    The v3.5 ranker chooses a guard set after effects are estimated. One could
    replace it with another learned condition network, but not a hidden oracle.
    """
    obs=tuple(observations)
    action,n=_validate(obs)
    selected,scored=learned_effects(obs,effect_net,threshold=threshold)
    if not selected:
        return Discovery('insufficient_effect_evidence',None,scored,0,0)
    if minimum_margin and any(abs(p-threshold)<minimum_margin for _,p in scored):
        return Discovery('ambiguous_effect_evidence',None,scored,len(selected),0)
    adds=tuple(sorted(atom for mode,atom in selected if mode=='add'))
    removes=tuple(sorted(atom for mode,atom in selected if mode=='remove'))
    from twm_v34.induce import VARIABLES
    if isinstance(guard_ranker,GuardEvidenceNet):
        g=guards_evidence(obs)
        guard_ranker.eval()
        with torch.no_grad():
            scores=torch.sigmoid(guard_ranker(g.features))
        chosen_guards=tuple(sorted(atom for atom,p in zip(g.templates,scores.tolist())
                                   if p>=guard_threshold))
        rule=Rule(action,VARIABLES[:n],chosen_guards,adds,removes)
        return Discovery('candidate_hypothesis',rule,scored,len(selected),len(g.templates))
    guard_sets=conditions_from_observations(obs,guard_limit)
    rules=[Rule(action,VARIABLES[:n],tuple(sorted(conds)),adds,removes)
           for conds in guard_sets]
    if guard_ranker is None:
        # Deliberately explicit non-neural baseline guard policy, not recommended
        # as evidence that the entire discovered rule is learned.
        chosen=rules[0]
    else:
        batch=encode_v35(obs,candidates=rules)
        guard_ranker.eval()
        with torch.no_grad():
            logit=guard_ranker(batch)
            chosen=rules[int(logit.argmax().item())]
    return Discovery('candidate_hypothesis',chosen,scored,len(selected),len(rules))


def save(model,path):
    torch.save({'format':'twm_v36_effect_binary_v1','width':model.width,
                'state':model.state_dict()},path)


def load(path):
    state=torch.load(path,map_location='cpu',weights_only=True)
    if state['format']!='twm_v36_effect_binary_v1':raise ValueError('Bad checkpoint format')
    model=EffectEvidenceNet(state['width']);model.load_state_dict(state['state'])
    return model.eval()
