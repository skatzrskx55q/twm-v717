"""TRAINING/EVALUATION ONLY: synthetic causal trials with distractors/controls.

This file holds labels and causal-world truth, NEVER imported by model.py.
Interventions mark performed=True vs matched no-action controls.
Multiple before->after pairs use different object IDs but share opaque
predicate tokens only *within a task*. All tokens are unseen across seeds.
"""
from __future__ import annotations
from dataclasses import dataclass
import random
from twm.schema import Atom, Action, Rule, World
from .model import Observation, Pattern, parse_changes


@dataclass
class Trial:
    observations: tuple[Observation, ...]
    target: World
    target_action: Action
    truth: World
    causal_patterns: frozenset[Pattern]  # labels: TRAIN/EVAL ONLY
    difficulty: str


def make_trial(rng: random.Random, split='train', acted=4, controls=3,
               noises=6, causal=2, difficulty='standard',
               seen_prob=.94, latent_pattern=None, paired=False):
    """Generate hard matched controls with action-correlated nuisance facts.

    difficulty: standard, dense, shifted, control_copy, or observational.
    observational features can be statistically indistinguishable from causal;
    no reliable causal identification is possible in those cases.
    """
    if not 1<=acted<=12 or not 0<=controls<=12:raise ValueError('invalid trial size')
    assert difficulty in ('standard','dense','shifted','control_copy','observational')
    n_roles=rng.randint(2,4)
    name=f'{split}_act_{rng.getrandbits(60):015x}'
    cond=f'{split}_cond_{rng.getrandbits(60):015x}'
    def mk_pattern(op=None):
        op=op or rng.choice(['add','remove'])
        k=rng.randint(1,min(n_roles,4))
        return Pattern(op,f'{split}_pred_{rng.getrandbits(60):015x}',
                       tuple(rng.randrange(n_roles) for _ in range(k)))
    true={mk_pattern() for _ in range(causal)} if latent_pattern is None else set(latent_pattern)
    while len(true)<causal:true.add(mk_pattern())
    nuisance=[]
    for j in range(noises):
        p=mk_pattern()
        while p in true:p=mk_pattern()
        # The hard nuisance may co-occur with action, even on action-role objects.
        if difficulty=='control_copy':
            a,c=1.,1.
        elif difficulty=='observational':
            a,c=1.,0.
        elif difficulty=='shifted':
            a,c=rng.uniform(.55,.99), rng.uniform(.05,.65)
        else:
            a,c=rng.choice([.12,.3,.55,.85,.98]),rng.choice([.12,.32,.6,.86])
        nuisance.append((p,a,c))
    # Avoid accidentally generating identical symbols or identical role names.
    causal_effects=tuple(sorted(true))
    rs=tuple(f'arg{i}' for i in range(n_roles))
    public_rule=Rule(name,rs,(Atom(cond,(rs[0],)),),(),())
    def worldpair(j,performed):
        objs=tuple(f'{split}_obj_{j}_{i}_{rng.getrandbits(52):013x}' for i in range(n_roles))
        extra=f'{split}_unrelated_{j}_{rng.getrandbits(52):013x}'
        ent={x:'thing' for x in objs};ent[extra]='other'
        act=Action(name,objs)
        def ground(p):return Atom(p.predicate,tuple(objs[k] for k in p.roles))
        base={Atom(cond,(objs[0],)),Atom(f'{split}_bg_{j}_{rng.getrandbits(40):010x}',(extra,))}
        # Apply add/remove observational status; removals must be present before.
        for p in list(causal_effects)+[x[0] for x in nuisance]:
            if p.operation=='remove':base.add(ground(p))
        after=set(base)
        for p in causal_effects:
            # Some true changes are unobserved (partial recording), not no-ops.
            if performed and rng.random()<seen_prob:
                if p.operation=='add': after.add(ground(p))
                else: after.discard(ground(p))
        for p,a,c in nuisance:
            if rng.random()<(a if performed else c):
                if p.operation=='add':after.add(ground(p))
                else:after.discard(ground(p))
        # Non-action-related incidental changes: must be ignored by direct-role model.
        if rng.random()<.8:
            after.add(Atom(f'{split}_env_{j}_{rng.getrandbits(40):010x}',(extra,)))
        w=World(ent,frozenset(base),{name:public_rule})
        wnext=w.with_facts(after)
        return Observation(w,wnext,act,performed)
    if paired:
        if acted!=controls:raise ValueError('paired design requires equal acted and controls')
        observed=[]
        for pair_id in range(acted):
            base=worldpair(pair_id,False)
            # Both observations share the same BEFORE world and EXACT same
            # natural background changes. Only intervention varies.
            observed.append(Observation(base.before,base.after,base.action,
                                        False,group_id=pair_id))
            after=set(base.after.facts)
            for p in causal_effects:
                if rng.random()<seen_prob:
                    atom=Atom(p.predicate,tuple(base.action.args[k] for k in p.roles))
                    if p.operation=='add':after.add(atom)
                    else:after.discard(atom)
            observed.append(Observation(base.before,base.before.with_facts(after),
                                        base.action,True,group_id=pair_id))
        rng.shuffle(observed)
        observations=tuple(observed)
    else:
        flags=[True]*acted+[False]*controls
        rng.shuffle(flags)
        observations=tuple(worldpair(j,performed) for j,performed in enumerate(flags))
    obs_target=worldpair(10000,False)
    target=obs_target.before
    truth_set=set(target.facts)
    for p in causal_effects:
        atom=Atom(p.predicate,tuple(obs_target.action.args[k] for k in p.roles))
        if p.operation=='add':truth_set.add(atom)
        else:truth_set.discard(atom)
    return Trial(observations,target,obs_target.action,
                 target.with_facts(truth_set),frozenset(true),difficulty)
