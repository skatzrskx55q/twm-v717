"""Learned effect discovery from *multiple* demonstrations and controls.

Public inference sees only paired observed states, attempted action bindings,
and whether action was performed. Names of objects/predicates are opaque.

Role binding and observation differencing are syntax/data preparation (cf.
representation in the manifest); the learned network, not an oracle, chooses
which candidate edits generalise. Decoder applies only its chosen sparse edits.

Scope: effects whose arguments bind directly to action roles (arity <= 4).
No inference-time import of training truth, label maps or oracle.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Sequence
import torch
from torch import nn
from twm.schema import Atom, World, Action


@dataclass(frozen=True)
class Observation:
    before: World
    after: World
    action: Action
    performed: bool
    group_id: int | None = None  # matched randomized intervention identifier


@dataclass(frozen=True, order=True)
class Pattern:
    operation: str  # 'add' or 'remove'
    predicate: str
    roles: tuple[int, ...]


def parse_changes(obs: Observation) -> frozenset[Pattern]:
    if len(set(obs.action.args)) != len(obs.action.args):
        raise ValueError('v2.7 direct-role prototype requires distinct action arguments')
    if set(obs.before.entities) != set(obs.after.entities):
        raise ValueError('v2.7 does not yet support entity creation/removal')
    roles = {obj: i for i, obj in enumerate(obs.action.args)}
    found = set()
    for operation, atoms in (('add', obs.after.facts - obs.before.facts),
                             ('remove', obs.before.facts - obs.after.facts)):
        for atom in atoms:
            if all(arg in roles for arg in atom.args):
                found.add(Pattern(operation, atom.pred, tuple(roles[a] for a in atom.args)))
    return frozenset(found)


def candidate_table(observations: Sequence[Observation]):
    """Purely syntactic union of observed deltas, never enumerates target effects."""
    if not observations or not any(x.performed for x in observations):
        raise ValueError('Need at least one acted demonstration')
    action = observations[0].action.name
    arity = len(observations[0].action.args)
    for obs in observations:
        if obs.action.name != action or len(obs.action.args) != arity:
            raise ValueError('Observations must describe the same action signature')
    sets = tuple(parse_changes(obs) for obs in observations)
    patterns = tuple(sorted(set().union(*sets)))
    return patterns, sets


def pattern_features(observations: Sequence[Observation], patterns, change_sets,
                     device='cpu') -> torch.Tensor:
    """Permutation-invariant frequencies, not hand-written causal decisions.

    Equalities/relabeling are syntactic features. All decision boundaries are
    learned from supervised training worlds. Note observational association is
    NOT inherently evidence of causality without intervention assumptions.
    """
    acted = [i for i, x in enumerate(observations) if x.performed]
    control = [i for i, x in enumerate(observations) if not x.performed]
    pairs={}
    for i,o in enumerate(observations):
        if o.group_id is not None:
            pairs.setdefault(o.group_id,{})[bool(o.performed)] = i
    paired=[p for p in pairs.values() if True in p and False in p]
    rows = []
    for pattern in patterns:
        # Counts are observable only. A real negative control may reveal that a
        # frequently changing fact was driven by unrelated environment changes.
        pa = sum(pattern in change_sets[i] for i in acted) / max(len(acted), 1)
        pc = sum(pattern in change_sets[i] for i in control) / max(len(control), 1)
        arity = len(pattern.roles)
        unique = len(set(pattern.roles))
        plus = float(pattern.operation == 'add')
        only_t=sum(pattern in change_sets[p[True]] and pattern not in change_sets[p[False]] for p in paired)/max(len(paired),1)
        only_c=sum(pattern in change_sets[p[False]] and pattern not in change_sets[p[True]] for p in paired)/max(len(paired),1)
        both=sum(pattern in change_sets[p[True]] and pattern in change_sets[p[False]] for p in paired)/max(len(paired),1)
        rows.append([
            pa, pc, pa - pc,
            min(len(acted), 8)/8, min(len(control), 8)/8,
            float(len(control) > 0), float(arity)/4,
            float(unique)/4, plus,
            pa*pa, pc*pc, pa*pc,
            only_t, only_c, both, float(len(paired)>0),
        ])
    if not rows: return torch.empty(0, 16, device=device)
    return torch.tensor(rows, device=device, dtype=torch.float32)


class CausalEffectSelector(nn.Module):
    """Small permutation-invariant, trainable multi-observation classifier."""
    def __init__(self, hidden=48):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(16, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, 1))
        self.default_threshold = .5

    def forward(self, observations: Sequence[Observation]):
        patterns, edits = candidate_table(observations)
        x = pattern_features(observations, patterns, edits, self.net[0].weight.device)
        return patterns, self.net(x).reshape(-1) if len(patterns) else x.new_zeros((0,))

    @torch.no_grad()
    def discover(self, observations: Sequence[Observation], threshold=.5,
                 ambiguity_band=.0):
        """Calibrated probs are NOT guaranteed; abstentions are explicit.

        abstain if a candidate is near the threshold; never silently guess.
        """
        self.eval()
        patterns, logits = self(observations)
        probabilities = logits.sigmoid().cpu().tolist()
        chosen=[]; uncertain=[]
        for pattern,prob in zip(patterns, probabilities):
            if abs(prob-threshold) <= ambiguity_band:
                uncertain.append((pattern, prob))
            elif prob >= threshold:
                chosen.append((pattern, prob))
        return {'selected':tuple(chosen), 'uncertain':tuple(uncertain),
                'all':tuple(zip(patterns, probabilities)),
                'status':'partial_ambiguous' if uncertain else 'complete'}


def apply_selection(world: World, action: Action, patterns: Sequence[Pattern]):
    """Sparse state writer, not semantic engine; uses ONLY model-selected edits.

    Inference can create a new predicate absent from world and public rules.
    """
    if len(set(action.args)) != len(action.args):
        raise ValueError('distinct action args required')
    facts=set(world.facts)
    for p in patterns:
        if any(i >= len(action.args) for i in p.roles):
            raise ValueError('incompatible action binding')
        atom=Atom(p.predicate,tuple(action.args[i] for i in p.roles))
        if p.operation=='add':facts.add(atom)
        elif p.operation=='remove':facts.discard(atom)
        else:raise ValueError(p.operation)
    return world.with_facts(facts)


class V27Transition:
    """Effects learned from multiple interventions; validity can be neural v2.6.

    The fallback used in effect-only benchmarks explicitly ASSUMES valid action
    and must never be confused with a universal precondition solver.
    """
    def __init__(self, selector, validity_predictor=None, threshold=.5,
                 ambiguity_band=.0,require_controls=True):
        self.selector=selector
        self.validity_predictor=validity_predictor
        self.threshold=threshold
        self.ambiguity_band=ambiguity_band
        self.require_controls=require_controls

    @torch.no_grad()
    def predict_audited(self, observations, world: World, action: Action):
        if self.require_controls and not any(not obs.performed for obs in observations):
            return world.copy(),None,{'status':'insufficient_controls','applied':0}
        if self.validity_predictor is not None:
            # Reuse trained v2.6 validity module on a public observed demo.
            from twm_v23.types import Demonstration
            acted=next(o for o in observations if o.performed)
            demo=Demonstration(acted.before,acted.action,acted.after)
            out=self.validity_predictor(demo,world,action)
            valid=float(out['validity'].sigmoid())>=.5
            probability=float(out['validity'].sigmoid())
        else:
            valid=True; probability=None  # explicit assumption in eval protocol
        if not valid:
            return world.copy(),False,{'status':'invalid_action','validity_probability':probability}
        diagnosis=self.selector.discover(observations,self.threshold,self.ambiguity_band)
        chosen=[x for x,p in diagnosis['selected']]
        # Conservative: do not apply any effects if a candidate is uncertain.
        if diagnosis['uncertain']:
            return world.copy(),True,{**diagnosis,'status':'partial_ambiguous',
                                     'validity_probability':probability,'applied':0}
        new=apply_selection(world,action,chosen)
        return new,True,{**diagnosis,'validity_probability':probability,'applied':len(chosen)}


def load(checkpoint, device='cpu'):
    saved=torch.load(checkpoint,map_location=device,weights_only=True)
    if saved.get('version')!='twm_v27_multiobs':raise ValueError('Wrong checkpoint version')
    model=CausalEffectSelector(hidden=saved['hidden']).to(device)
    model.load_state_dict(saved['state_dict'])
    model.eval()
    return model
