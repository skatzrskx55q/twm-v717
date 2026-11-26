"""Evaluation-only OOD graph grammar transformations for TWM v2.9.

No import from this module is allowed in twm_v29.predictor (neural inference).
The original v2.8 generator is reused for causal actions and paired evidence,
but its binary chains are transformed to higher-arity hypergraphs. A paired
world's *same* graph edge keeps its witness entities across before and after.

Tests challenge structure, not merely random identifier changes. All supports
and targets share syntactic predicate/argument-position meanings within a trial.
These experiments do not prove unknown-rule or physical-world generalization.
"""
from __future__ import annotations
import random
from dataclasses import dataclass
from twm.schema import Atom, World, Action
from twm_v27.model import Observation
from twm_v28.data import RemoteTrial, make_remote_trial


def _edge(a: Atom):
    return len(a.args) == 2 and ('_edge' in a.pred or 'bad_edge' in a.pred)


def make_structural_trial(rng: random.Random, *, grammar: str, hops=4,
                          pairs=3, difficulty='paired', noise=3,
                          distractors=2, invalid=False, seed_label='structural') -> RemoteTrial:
    """Produce binary/ternary/quaternary branching controls with ground truth.

    `bridge_broken` is intentionally underdetermined: we do NOT claim to know
    the correct causal result, only assess whether predictor abstains.
    """
    if grammar not in ('binary','ternary','quaternary','fork','bridge_broken','role_scrambled','predicate_swap'):
        raise ValueError('Unknown structural grammar')
    raw=make_remote_trial(rng,split=seed_label,hops=hops,pairs=pairs,
                          difficulty=difficulty,noise=noise,distractors=distractors,invalid=invalid)
    if grammar=='binary':return raw
    arity={'ternary':3,'quaternary':4,'fork':3,'bridge_broken':3,'role_scrambled':3,'predicate_swap':3}[grammar]
    # One shared ordered role-permutation per predicate within each trial.
    all_worlds=[o.before for o in raw.observations]+[o.after for o in raw.observations]+[raw.target,raw.truth]
    edge_labels=sorted({a.pred for w in all_worlds for a in w.facts if _edge(a)})
    permutations={p: tuple(rng.sample(range(arity),arity)) for p in edge_labels}
    # extra witness node names are derived from unique, world-local edge inputs;
    # stable across before/after and target/truth, NEVER consulted at prediction.
    def transform(w: World):
        facts=set();entities=dict(w.entities)
        for atom in w.facts:
            if not _edge(atom):
                facts.add(atom);continue
            witnesses=[]
            for index in range(arity-2):
                witness=f'{atom.pred}__{atom.args[0]}__{atom.args[1]}__w{index}'
                entities[witness]=f'witness_role_{index}'
                witnesses.append(witness)
            roles=[atom.args[0]]+witnesses+[atom.args[1]]
            perm=permutations[atom.pred]
            facts.add(Atom(atom.pred,tuple(roles[i] for i in perm)))
        return World(entities,frozenset(facts),dict(w.rules))
    obs=tuple(Observation(transform(o.before),transform(o.after),o.action,o.performed,o.group_id)
              for o in raw.observations)
    target=transform(raw.target);truth=transform(raw.truth)
    if grammar=='fork':
        # Structural novelty: high-arity branches anchored at the actor, with
        # alternate endpoints. These are public facts, not hidden labels.
        branch_pred=f'{seed_label}_parallel_fork_{rng.getrandbits(40)}'
        def augment(w,action):
            entities=dict(w.entities);facts=set(w.facts)
            root=action.args[0]
            for i in range(2):
                arm=f'{root}__forkarm{i}';term=f'{root}__forkterm{i}'
                entities[arm]='intermediate';entities[term]='endpoint'
                facts.add(Atom(branch_pred,(root,arm,term)))
            return World(entities,frozenset(facts),dict(w.rules))
        obs=tuple(Observation(augment(o.before,o.action),augment(o.after,o.action),o.action,o.performed,o.group_id)
                  for o in obs)
        target=augment(target,raw.target_action);truth=augment(truth,raw.target_action)
    if grammar in ('bridge_broken','role_scrambled','predicate_swap'):
        # Damage exactly ONE last-bridge relation of the *causal endpoint*.
        # The endpoint becomes unsupported by the observed graph correspondence.
        # Ground truth is purposefully UNKNOWN.
        # We record target state as truth placeholder but never score state on
        # broken bridges: only abstention vs unsupported extrapolation.
        edge_preds=sorted({a.pred for a in target.facts if '_edge' in a.pred and 'bad_edge' not in a.pred})
        if not edge_preds:raise AssertionError('no path edge found')
        chosen=next((x for x in edge_preds if f'_edge{hops-1}_' in x), edge_preds[-1])
        # Invalidate specifically the endpoint's LAST attachment. Changing
        # witness/witness slots without touching endpoint might leave a valid
        # grounding and would make this negative label unjustified.
        added=raw.truth.facts-raw.target.facts
        if not added:raise ValueError('requires positive effect to locate endpoint')
        endpoint=next(iter(sorted(added))).args[0]
        affected=[a for a in target.facts if a.pred==chosen and endpoint in a.args]
        if len(affected)!=1:raise ValueError("target bridge not unique")
        old=affected[0]
        facts=set(target.facts);facts.remove(old)
        if grammar=='predicate_swap':
            facts.add(Atom(f'{old.pred}__unseen',old.args))
        elif grammar=='role_scrambled':
            j=old.args.index(endpoint)
            k=(j+1)%3
            args=list(old.args);args[j],args[k]=args[k],args[j]
            facts.add(Atom(old.pred,tuple(args)))
        target=target.with_facts(facts)
        truth=target.copy()
    return RemoteTrial(obs,target,raw.target_action,truth,raw.causal,hops,grammar,raw.target_valid)
