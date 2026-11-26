"""Evaluation-only out-of-hypothesis-family test: XOR causal law.

XOR is not in the 17 trained monotone hypotheses; the predictor receives ONLY
observations, not the tag, logic function, or target truth from this file.
"""
from __future__ import annotations
from dataclasses import replace
from twm.schema import Atom
from twm_v34.induce import Observation
from .data import make_transfer


def xor_trial(seed,hops,mode):
    task=make_transfer(seed,hops=hops,effects=3,mode=mode)
    observed=[]
    preds={a.pred for a in task.observations[-1].after.facts if a.pred.startswith('fx_')}
    for obs in task.observations:
        c=[any(a.pred==p for a in obs.before.facts) for p in task.contexts]
        fire=bool(obs.attempted)^bool(c[0])^bool(c[1])
        cleaned={a for a in obs.after.facts if a.pred not in preds}
        if fire:
            # Synthetic-generator knowledge is allowed HERE only.
            endpoint=next(x for x in obs.before.entities if x.endswith(f'_{hops}'))
            cleaned.update(Atom(p,(endpoint,)) for p in preds)
        observed.append(Observation(obs.before,obs.action,obs.after.with_facts(cleaned),
                                    obs.attempted,obs.succeeded))
    truth={a for a in task.target.facts if a.pred not in preds}
    if bool(mode[0])^bool(mode[1])^bool(mode[2]):
        truth.update(Atom(p,(task.correct_effect_target,)) for p in preds)
    return replace(task,observations=tuple(observed),truth=task.target.with_facts(truth))
