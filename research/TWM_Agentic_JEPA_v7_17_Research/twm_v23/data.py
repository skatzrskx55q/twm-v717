"""TRAINING/EVALUATION ONLY: a hidden synthetic process creates supervised labels.

The target World deliberately has NO effects in its rules. The prediction model
receives a previous observed example (before, after, action), plus the target
world/action. Independent arbitrary symbol strings are regenerated every episode.
It must infer/copy edit predicate symbols and map demonstrated action roles.
"""
from __future__ import annotations
from dataclasses import dataclass
from .types import Demonstration
import random
from twm.schema import Atom, Action, Rule, World
from twm.oracle import step as oracle_step  # ONLY data generation; never model


@dataclass(frozen=True)
class Task:
    demonstration: Demonstration
    target: World
    action: Action
    truth: World
    valid: bool
    causal_source_atoms: frozenset[Atom]  # supervision only, NEVER passed to model
    split: str
    alignment: dict[str,str]   # training/evaluation ONLY


def symbol(rng: random.Random, group: str, split: str):
    # No token-label overlap across train/validation/heldout splits.
    return f'{split}_{group}_{rng.getrandbits(56):014x}'


def episode(rng: random.Random, split='train', arity=None, add_count=None,
            remove_count=None, noise_count=None, valid=None) -> Task:
    arity = arity or rng.randint(2, 4)
    add_count = add_count if add_count is not None else rng.randint(1, 3)
    remove_count = remove_count if remove_count is not None else rng.randint(1, 3)
    noise_count = noise_count if noise_count is not None else rng.randint(1, 3)
    valid = bool(rng.getrandbits(1)) if valid is None else valid
    assert 1 <= arity <= 4 and 0 <= noise_count <= 8
    params=tuple(f'role{i}' for i in range(arity))
    name=symbol(rng,'action',split)
    add_templates=[]; remove_templates=[]
    for op, n, dest in [('create',add_count,add_templates),('erase',remove_count,remove_templates)]:
        for _ in range(n):
            n_args=rng.randint(1, 4)
            indices=[rng.randrange(arity) for _ in range(n_args)]
            dest.append(Atom(symbol(rng,op,split),tuple(params[i] for i in indices)))
    cond_name=symbol(rng,'precond',split)
    cond_tpl=Atom(cond_name,(params[0],params[-1]))
    hidden_rule=Rule(name,params,(cond_tpl,),tuple(add_templates),tuple(remove_templates))
    public_rule=Rule(name,params,(cond_tpl,),(),())  # NO effects available at inference

    def build_world(side):
        ids=tuple(symbol(rng,side+f'_e{i}',split) for i in range(arity))
        unrelated=tuple(symbol(rng,side+f'_noise{i}',split) for i in range(4))
        entities={v:'actor' for v in ids}
        entities.update({v:'other' for v in unrelated})
        act=Action(name,ids)
        fact_set={Atom(cond_name,(ids[0],ids[-1]))}
        for pattern in remove_templates:
            fact_set.add(Atom(pattern.pred,tuple(ids[params.index(p)] for p in pattern.args)))
        for i in range(3):
            fact_set.add(Atom(symbol(rng,side+'_background',split),(unrelated[i],)))
        return World(entities,frozenset(fact_set),{name:hidden_rule}),act,unrelated

    demo_hidden,source_action,source_extras=build_world('source')
    example_after,successful=oracle_step(demo_hidden,source_action)
    assert successful
    causal=demo_hidden.facts.symmetric_difference(example_after.facts)
    # Simulate incidental environmental changes in the observed example. They
    # involve objects outside the source action; target should not copy them.
    before=set(demo_hidden.facts);after=set(example_after.facts)
    for _ in range(noise_count):
        a=Atom(symbol(rng,'incidental',split), (rng.choice(source_extras),))
        if rng.random()<.5:
            after.add(a)  # unrelated addition
        else:
            before.add(a)  # unrelated removal
    demo=Demonstration(demo_hidden.with_facts(before),source_action,
                       demo_hidden.with_facts(after))
    target_hidden,target_action,_=build_world('target')
    if not valid:
        target_hidden=target_hidden.with_facts(target_hidden.facts-{Atom(cond_name,(target_action.args[0],target_action.args[-1]))})
    truth,truth_valid=oracle_step(target_hidden,target_action)
    assert truth_valid == valid
    # Crucial: strip hidden effect templates from BOTH public target and demo.
    stripped=World(dict(target_hidden.entities),target_hidden.facts,{name:public_rule})
    bare_demo=Demonstration(World(demo.before.entities,demo.before.facts,{name:public_rule}),
                            demo.action,World(demo.after.entities,demo.after.facts,{name:public_rule}))
    assert all(not r.additions and not r.removals for r in stripped.rules.values())
    return Task(bare_demo,stripped,target_action,
                World(dict(truth.entities),truth.facts,{name:public_rule}),valid,
                frozenset(causal),split,dict(zip(source_action.args,target_action.args)))


def indirect_episode(rng: random.Random, split='indirect', reverse=False, hops=1) -> Task:
    """New family NOT in training: effect argument is a related non-action entity.

    Hidden causal mapping for labels only: the neighbor of role0 in a relation
    with a fresh, previously unseen predicate. This is an intentional falsifier
    of v2.3's action-role-only generation assumptions.
    """
    base=episode(rng,split=split,arity=3,add_count=1,remove_count=1,
                 noise_count=0,valid=True)
    demo=base.demonstration
    link_pred=symbol(rng,'related',split)
    out_pred=symbol(rng,'related_new_effect',split)
    src_neighbor=symbol(rng,'src_neighbor',split)
    tgt_neighbor=symbol(rng,'tgt_neighbor',split)
    assert hops in (1,2)
    # Keep link fact identical across demonstration before and after: it is
    # background relational structure, NOT a demonstrated edit.
    def new_entity(world, id):
        clone=world.copy();clone.entities[id]='attached';return clone
    sb=new_entity(demo.before,src_neighbor)
    sa=new_entity(demo.after,src_neighbor)
    if hops==1:
        link_s=Atom(link_pred,(src_neighbor,demo.action.args[0]) if reverse else
                    (demo.action.args[0],src_neighbor))
        source_links={link_s}
    else:
        intermediate=symbol(rng,'source_intermediate',split)
        sb.entities[intermediate]='intermediate';sa.entities[intermediate]='intermediate'
        link_pred2=symbol(rng,'related_hop2',split)
        source_links={Atom(link_pred,(demo.action.args[0],intermediate)),
                      Atom(link_pred2,(intermediate,src_neighbor))}
    sb=sb.with_facts(sb.facts|source_links)
    source_result=Atom(out_pred,(src_neighbor,))
    sa=sa.with_facts(sa.facts|source_links|{source_result})
    new_demo=Demonstration(sb,demo.action,sa)
    target=new_entity(base.target,tgt_neighbor)
    if hops==1:
        link_t=Atom(link_pred,(tgt_neighbor,base.action.args[0]) if reverse else
                    (base.action.args[0],tgt_neighbor))
        target_links={link_t}
    else:
        intermediate_t=symbol(rng,'target_intermediate',split)
        target.entities[intermediate_t]='intermediate'
        target_links={Atom(link_pred,(base.action.args[0],intermediate_t)),
                      Atom(link_pred2,(intermediate_t,tgt_neighbor))}
    target=target.with_facts(target.facts|target_links)
    truth=new_entity(base.truth,tgt_neighbor)
    target_result=Atom(out_pred,(tgt_neighbor,))
    if hops==2:truth.entities[intermediate_t]='intermediate'
    truth=truth.with_facts(truth.facts|target_links|{target_result})
    return Task(new_demo,target,base.action,truth,True,
                base.causal_source_atoms|{source_result},split,
                {**base.alignment,src_neighbor:tgt_neighbor})
