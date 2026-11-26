"""Training and benchmark only: artificial, **observable** source-domain regimes.

The generator stipulates which experimental worlds share a mechanism. Matching
regime markers are given as stable unary facts, never as a private oracle key to
inference. If a marker is absent or mismatched, the TARGET OUTCOME IS NOT
IDENTIFIABLE from available observations, and the evaluation asks for abstain.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Sequence
import random
from twm.schema import World,Atom
from twm_v27.model import Observation
from twm_v31.data import make_mixed_trial
from twm_v32.gate import MERGE,RULE_ONLY,ABSTAIN

@dataclass(frozen=True)
class GateTrial:
    world: World
    action: object
    observations: tuple[Observation,...]
    label: int
    truth: World|None
    source_kind: str
    depth: int


def _tag(w:World,obj:str,pred:str|None)->World:
    if pred is None:return w.copy()
    return w.with_facts(set(w.facts)|{Atom(pred,(obj,))})


def make_trial(rng:random.Random, kind:str='matched',depth:int=4,
               difficulty='paired')->GateTrial:
    t=make_mixed_trial(rng,depth=depth,difficulty=difficulty)
    target_marker='regime_'+str(rng.getrandbits(48))
    foreign_marker='regime_'+str(rng.getrandbits(48))
    dst_marker=target_marker if kind!='without_tag' else None
    src_marker=target_marker if kind!='foreign' else foreign_marker
    w=_tag(t.world,t.action.args[0],dst_marker)
    obs=[]
    for o in t.observations:
        pred=src_marker
        if kind=='mixed_sources' and len(obs)%4==0:pred=foreign_marker
        b=_tag(o.before,o.action.args[0],pred)
        after=_tag(o.after,o.action.args[0],pred)
        if kind=='stable':
            # Controls and interventions exhibit no effect; observation branch
            # has no candidate changes. This is weak evidence, not completeness.
            after=b.copy()
        obs.append(Observation(b,after,o.action,o.performed,o.group_id))
    if kind=='no_control':obs=[o for o in obs if o.performed]
    if kind in ('foreign','without_tag','mixed_sources','no_control'):
        label=ABSTAIN;truth=None
    elif kind=='stable':
        label=RULE_ONLY;truth=_tag(t.rule_only_truth,t.action.args[0],dst_marker)
    elif kind=='matched':
        label=MERGE;truth=_tag(t.truth,t.action.args[0],dst_marker)
    else:raise ValueError(kind)
    return GateTrial(w,t.action,tuple(obs),label,truth,kind,depth)


def make_cases(seed:int,n_each:int,depths=(2,4,7),
               kinds=('matched','stable','foreign','without_tag','mixed_sources','no_control'),
               difficulty='paired'):
    rng=random.Random(seed);cases=[]
    for kind in kinds:
        for _ in range(n_each):
            cases.append(make_trial(rng,kind,rng.choice(depths),difficulty))
    rng.shuffle(cases)
    return cases
