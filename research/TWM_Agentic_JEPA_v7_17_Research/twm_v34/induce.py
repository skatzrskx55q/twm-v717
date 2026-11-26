"""v3.4 bounded hypothesis induction from *observed* transitions.

No oracle/data generation imports; candidate construction is finite structural
enumeration from witnessed predicates. Candidate ranking is a trained neural
network; structural statistics below are evidence from previous observations,
NOT a hidden simulator invoked to supply future world states. Future outcomes
are predicted by v3.0's trained neural transition in the exploration stage.

Limits: effects must have been observed and reference action participants;
positive preconditions only, arity <=4, <=2 conditions and <=3 effects. Hypotheses
are candidate explanations, not discovered truths or calibrated beliefs.
"""
from __future__ import annotations
from dataclasses import dataclass
from itertools import combinations
from typing import Sequence
import math
import torch
from torch import nn
from twm.schema import Atom, Rule, Action, World

VARIABLES=('v0','v1','v2','v3')
FEATURE_DIM=16

@dataclass(frozen=True)
class Observation:
    before: World
    action: Action
    after: World
    attempted: bool = True
    succeeded: bool | None = True

    def __post_init__(self):
        if self.attempted and self.succeeded is None:
            raise ValueError('Need observed success/failure for attempted action')
        if not self.attempted and self.succeeded is not None:
            raise ValueError('Control observation must have succeeded=None')
        if self.before.entities != self.after.entities:
            raise ValueError('v3.4 does not support entity creation or deletion')
        if self.before.rules or self.after.rules:
            raise ValueError('Rule-induction observations must hide world rules')


def lift(atom: Atom, action: Action):
    """Return role-normalized fact only if its arguments are action objects."""
    if len(set(action.args))!=len(action.args):
        return None
    mapping={entity:VARIABLES[i] for i,entity in enumerate(action.args)}
    if not all(entity in mapping for entity in atom.args):
        return None
    return Atom(atom.pred,tuple(mapping[a] for a in atom.args))


def ground(atom: Atom, action: Action):
    mapping={VARIABLES[i]:name for i,name in enumerate(action.args)}
    return Atom(atom.pred,tuple(mapping.get(a,a) for a in atom.args))


def _facts_as_templates(facts,action):
    return {templ for atom in facts if (templ:=lift(atom,action)) is not None}


def _delta(o):
    return (_facts_as_templates(o.after.facts-o.before.facts,o.action),
            _facts_as_templates(o.before.facts-o.after.facts,o.action))


def _candidate_key(rule):
    return (tuple(sorted(rule.conditions)),tuple(sorted(rule.additions)),tuple(sorted(rule.removals)))


def _validate(obs:Sequence[Observation]):
    if not obs:raise ValueError('No observations')
    name=obs[0].action.name
    n=len(obs[0].action.args)
    if n<1 or n>4:raise ValueError('Supported action arity: 1..4')
    if any(o.action.name!=name or len(o.action.args)!=n for o in obs):
        raise ValueError('Observations must share one action signature')
    if any(len(set(o.action.args))!=n for o in obs):
        raise ValueError('Repeated action participants not supported by this experimental inducer')
    if not any(o.attempted and o.succeeded for o in obs):
        raise ValueError('Need at least one successful intervention')
    return name,n


def propose(obs:Sequence[Observation], max_conditions=2,max_effects=3, max_pool=6):
    """Enumerate hypotheses using *only measured before/after atoms*.

    Not a semantic transition oracle: no labels for future events and no
    pre-specified true rule enter the candidate generation process.
    """
    name,n=_validate(obs)
    successes=[o for o in obs if o.attempted and o.succeeded]
    failures=[o for o in obs if o.attempted and not o.succeeded]
    controls=[o for o in obs if not o.attempted]
    condcounts={}
    for o in successes:
        for a in _facts_as_templates(o.before.facts,o.action):
            condcounts[a]=condcounts.get(a,0)+1
    badcounts={}
    for o in failures:
        for a in _facts_as_templates(o.before.facts,o.action):
            badcounts[a]=badcounts.get(a,0)+1
    # Conditions must have some positive support and be relevant to action success.
    cond_pool=sorted(condcounts,key=lambda a:(
        -(condcounts[a]/len(successes)-badcounts.get(a,0)/max(1,len(failures))),
        -condcounts[a],a))[:max_pool]
    effect_counts={}
    ctrl_counts={}
    for o in successes:
        adds,rems=_delta(o)
        for typ,items in (('add',adds),('remove',rems)):
            for atom in items:effect_counts[(typ,atom)]=effect_counts.get((typ,atom),0)+1
    for o in controls:
        adds,rems=_delta(o)
        for typ,items in (('add',adds),('remove',rems)):
            for atom in items:ctrl_counts[(typ,atom)]=ctrl_counts.get((typ,atom),0)+1
    # Bounded lexical pool: new predicates may be proposed only after an observation.
    eff_pool=sorted(effect_counts,key=lambda k:(
        -(effect_counts[k]/len(successes)-ctrl_counts.get(k,0)/max(1,len(controls))),
        -effect_counts[k],k))[:max_pool]
    cond_sets=[()]
    for size in range(1,min(max_conditions,len(cond_pool))+1):
        cond_sets.extend(combinations(cond_pool,size))
    effect_sets=[]
    for size in range(1,min(max_effects,len(eff_pool))+1):
        effect_sets.extend(combinations(eff_pool,size))
    seen=set();rules=[]
    for conds in cond_sets:
        for effs in effect_sets:
            adds=tuple(sorted(a for mode,a in effs if mode=='add'))
            rems=tuple(sorted(a for mode,a in effs if mode=='remove'))
            rule=Rule(name,VARIABLES[:n],tuple(sorted(conds)),adds,rems)
            key=_candidate_key(rule)
            if key not in seen:
                rules.append(rule);seen.add(key)
    return rules


def observed_context(obs):
    """Cache structural measurements, never unseen outcomes."""
    return [(o,_facts_as_templates(o.before.facts,o.action),*_delta(o)) for o in obs]


def features(rule:Rule, obs:Sequence[Observation], context=None):
    """Statistical evidence features; never evaluates unobserved transitions.

    Condition presence and witnessed deltas are measured in prior real/external
    observations. Scores only rank *hypotheses*; they are not future outcomes.
    """
    records=context if context is not None else observed_context(obs)
    success=[record for record in records if record[0].attempted and record[0].succeeded]
    failures=[record for record in records if record[0].attempted and not record[0].succeeded]
    controls=[record for record in records if not record[0].attempted]
    tpos=tn=fp=fn=0
    total_match=total_missing=total_extra=0
    individual_support=[]
    for o,facts,adds,rems in success+failures:
        met=all(c in facts for c in rule.conditions)
        if o.succeeded:
            if met:tpos+=1
            else:fn+=1
            wantadd=set(rule.additions);wantrem=set(rule.removals)
            total_match+=len(wantadd & adds)+len(wantrem & rems)
            total_missing+=len((wantadd-adds))+len((wantrem-rems))
            total_extra+=len((adds-wantadd))+len((rems-wantrem))
        else:
            if met:fp+=1
            else:tn+=1
    for c in rule.conditions:
        individual_support.append(sum(c in facts for _,facts,_,_ in success)/len(success))
    control_effect=0
    for o,facts,adds,rems in controls:
        control_effect+=len(set(rule.additions)&adds)+len(set(rule.removals)&rems)
    ns=max(1,len(success));nf=max(1,len(failures));nc=max(1,len(controls))
    all_delta=sum(len(adds)+len(rems) for _,_,adds,rems in success)
    n_eff=len(rule.additions)+len(rule.removals)
    vector=[tpos/ns,tn/nf,fp/nf,fn/ns,
        total_match/max(1,n_eff*ns),total_missing/max(1,n_eff*ns),
        total_extra/max(1,all_delta),control_effect/max(1,n_eff*nc),
        len(rule.conditions)/2,len(rule.additions)/2,len(rule.removals)/2,
        len(success)/8,len(failures)/8,len(controls)/8,
        min(individual_support,default=1.),
        total_match/max(1,all_delta)]
    return vector


def mdl_score(vec):
    """Strong non-neural baseline using exactly the same observed features."""
    tp,tn,fp,fn,match,miss,extra,ctrl,conds,adds,rems,*_=vec
    return (5*tp+2*tn-6*fp-7*fn+5*match-5*miss-3*extra-3*ctrl
            -0.12*conds-0.1*(adds+rems))


class HypothesisRanker(nn.Module):
    def __init__(self,width=48):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(FEATURE_DIM,width),nn.ReLU(),
            nn.Linear(width,width),nn.ReLU(),nn.Linear(width,1))
        self.width=width
    def forward(self,x):
        return self.net(x).squeeze(-1)


@dataclass
class HypothesisResult:
    status:str
    ranked:list[tuple[float,Rule]]
    generated_count:int
    witnessed_effects:int


def rank_hypotheses(observations, model:HypothesisRanker|None=None,
                    method='neural', top_k=5):
    obs=tuple(observations)
    candidates=propose(obs)
    if not candidates:return HypothesisResult('no_witnessed_effect',[],0,0)
    ctx=observed_context(obs)
    vec=torch.tensor([features(r,obs,ctx) for r in candidates],dtype=torch.float32)
    if method=='neural':
        if model is None:raise ValueError('Trained neural ranker required')
        with torch.no_grad():
            model.eval();scores=model(vec).cpu().tolist()
    elif method=='mdl':scores=[mdl_score(v) for v in vec.tolist()]
    else:raise ValueError('Unknown ranking method')
    ranked=sorted(zip(scores,candidates),key=lambda x:(-x[0],_candidate_key(x[1])))
    # This is coverage/identifiability status, *not* a calibrated probability.
    n_success=sum(o.attempted and o.succeeded for o in obs)
    status='candidate_hypotheses' if n_success>=2 else 'insufficient_evidence'
    return HypothesisResult(status,ranked[:top_k],len(candidates),
                            len({_candidate_key(r)[1:] for r in candidates}))


def save_ranker(model,path):
    torch.save({'format':'twm_v34_ranker_v1','width':model.width,
                'model':model.state_dict(),'features':FEATURE_DIM},path)


def load_ranker(path):
    obj=torch.load(path,map_location='cpu',weights_only=True)
    if obj['format']!='twm_v34_ranker_v1' or obj['features']!=FEATURE_DIM:
        raise ValueError('Unexpected v3.4 checkpoint')
    mdl=HypothesisRanker(obj['width'])
    mdl.load_state_dict(obj['model'])
    return mdl.eval()
