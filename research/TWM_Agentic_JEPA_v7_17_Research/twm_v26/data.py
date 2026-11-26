"""Synthetic multi-action benchmark GENERATOR and TRUTH ENGINE ONLY.

This module is never imported by rollout.py. World dynamics for evaluation are
assembled from known ground-truth deltas of independently generated tasks.
The model receives NONE of the deltas, validity labels or truth trajectory.

Episode: distinct random actions share two target entities. Action i must create
an observed novel binary predicate which is the *precondition* of action i+1.
An optional external rule switch temporarily invalidates a chosen action and
is then reverted before the retry. No teacher-forced transition during rollout.
"""
from __future__ import annotations
import random
from dataclasses import dataclass,replace
from twm.schema import Action, Atom, Rule, World, bind_pattern
from twm_v23.types import Demonstration
from twm_v25.data import multi_hop_episode
from .rollout import Request


@dataclass(frozen=True)
class Episode:
    initial: World
    requests: tuple[Request,...]
    truths: tuple[World,...]
    validity: tuple[bool,...]
    kind: str
    chain_length: int


def remap_atom(atom,rename):
    return Atom(atom.pred,tuple(rename.get(a,a) for a in atom.args))


def remap_world(world,rename):
    entities={rename.get(k,k):v for k,v in world.entities.items()}
    facts=frozenset(remap_atom(f,rename) for f in world.facts)
    return World(entities,facts,dict(world.rules))


def make_episode(rng:random.Random,length=4,hop_range=(1,4),
                 switched=False,distractors=1,kind='linked',
                 condition_mode='original',link_arity=2) -> Episode:
    if length<2 or length>10:raise ValueError('length must be 2..10')
    if switched and length<3:raise ValueError('switch needs 3+ actions')
    if kind not in ('linked','independent'):raise ValueError(kind)
    if link_arity not in (2,3): raise ValueError('link_arity must be 2 or 3')
    if condition_mode not in ('original','conjunction_present','conjunction_missing'):
        raise ValueError(condition_mode)
    if not (1<=hop_range[0]<=hop_range[1]<=10):raise ValueError(hop_range)
    parts=[]
    role0='shared_target_actor_0';roleN='shared_target_actor_last'
    for j in range(length):
        raw=multi_hop_episode(rng,split=f'v26_{rng.getrandbits(48):012x}',
            hops=rng.randint(*hop_range),distractors=distractors,valid=True)
        if link_arity==3:
            # Structural OOD: observed binary path edges become ternary links
            # with an action-root context argument, consistently on both sides.
            # These are INPUT facts, not a precomputed path or chosen endpoint.
            edge_preds={a.pred for a in raw.demonstration.before.facts
                        if len(a.args)==2 and '_edge_' in a.pred}
            def ternary(w,root):
                return w.with_facts({Atom(a.pred,a.args+(root,))
                              if a.pred in edge_preds and len(a.args)==2 else a
                              for a in w.facts})
            demo=Demonstration(
                ternary(raw.demonstration.before,raw.demonstration.action.args[0]),
                raw.demonstration.action,
                ternary(raw.demonstration.after,raw.demonstration.action.args[0]))
            raw=replace(raw,demonstration=demo,
                        target=ternary(raw.target,raw.action.args[0]),
                        truth=ternary(raw.truth,raw.action.args[0]))
        rename={raw.action.args[0]:role0,raw.action.args[-1]:roleN}
        target=remap_world(raw.target,rename)
        truth=remap_world(raw.truth,rename)
        action=Action(raw.action.name,tuple(rename.get(a,a) for a in raw.action.args))
        rule=target.rules[action.name]
        assert len(rule.conditions)==1
        condition=bind_pattern(rule.conditions[0],rule,action)
        assert condition.args==(role0,roleN)
        parts.append(dict(raw=raw, target=target, truth=truth,
                          action=action, precond=condition,
                          add=truth.facts-target.facts,
                          remove=target.facts-truth.facts))
    initial_entities={}; initial_facts=set();rules={}
    for j,p in enumerate(parts):
        for key,typ in p['target'].entities.items():
            if key in initial_entities and initial_entities[key]!=typ:
                raise AssertionError(f'inconsistent type for shared entity {key}')
            initial_entities[key]=typ
        initial_facts.update(p['target'].facts)
        rules.update(p['target'].rules)
    if kind=='linked':
        for p in parts[1:]:initial_facts.discard(p['precond'])
    if condition_mode!='original':
        chosen=parts[length//2]  # never the first action
        r=rules[chosen['action'].name]
        extra=Atom(f'v26_extra_condition_{rng.getrandbits(50):013x}',
                   (r.params[0],r.params[-1]))
        rules[r.action]=Rule(r.action,r.params,r.conditions+(extra,),(),())
        if condition_mode=='conjunction_present':
            initial_facts.add(Atom(extra.pred,(role0,roleN)))
    # In linked tasks, previous action's *observed* demonstrated delta is
    # augmented with a new causally produced predicate (previously unseen to
    # v2.5). This fact is the next action's required condition.
    requests=[];effects=[]
    for j,p in enumerate(parts):
        demo=p['raw'].demonstration
        add=set(p['add']);remove=set(p['remove'])
        if kind=='linked' and j+1<len(parts):
            next_condition=parts[j+1]['precond']
            s_action=demo.action
            src_condition=Atom(next_condition.pred,(s_action.args[0],s_action.args[-1]))
            # A before->after observable example, not a target truth label.
            if src_condition in demo.before.facts:raise AssertionError('rare symbol collision')
            after=demo.after.with_facts(set(demo.after.facts)|{src_condition})
            demo=Demonstration(demo.before,s_action,after)
            add.add(next_condition)
        requests.append(Request(demo,p['action'],tag=f'action_{j}'))
        effects.append((frozenset(add),frozenset(remove)))
    if switched:
        ix=length//2
        request=requests[ix]
        original=rules[request.action.name]
        ghost=Atom(f'v26_new_condition_{rng.getrandbits(52):013x}',
                   (original.params[0],original.params[-1]))
        blocked=Rule(original.action,original.params,(ghost,),(),())
        requests.insert(ix, Request(request.demonstration,request.action,
                                    rule_update=blocked,tag=f'action_{ix}_blocked'))
        # The original request is retried with a new externally supplied rule.
        requests[ix+1]=Request(request.demonstration,request.action,
                              rule_update=original,tag=f'action_{ix}_restored')
    current=World(initial_entities,frozenset(initial_facts),rules)
    truths=[];validity=[]
    for req in requests:
        if req.rule_update is not None:
            current=World(dict(current.entities),current.facts,
                          {**current.rules,req.rule_update.action:req.rule_update})
        rule=current.rules.get(req.action.name)
        allowed=(rule is not None and len(rule.params)==len(req.action.args)
                 and all(bind_pattern(cond,rule,req.action) in current.facts
                         for cond in rule.conditions))
        validity.append(allowed)
        if allowed:
            idx=int(req.tag.split('_')[1])
            add,remove=effects[idx]
            current=current.with_facts((set(current.facts)-set(remove))|set(add))
        truths.append(current.copy())
    # Assert there really is a causal chain, not N independent actions.
    if kind=='linked' and not switched and condition_mode!='conjunction_missing' and not all(validity):
        raise AssertionError('generator failed to form valid dependent trajectory')
    if switched:
        assert validity[length//2] is False
        assert validity[length//2+1] is True
    return Episode(World(initial_entities,frozenset(initial_facts),rules),
                   tuple(requests),tuple(truths),tuple(validity),
                   kind+('_rule_switch' if switched else '')+'_'+condition_mode+f'_arity{link_arity}',length)
