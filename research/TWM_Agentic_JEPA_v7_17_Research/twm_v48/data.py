"""Evaluation/training ONLY: graph-shift worlds, never imported by inference.

Controlled source-target transfer tasks with cycles, multiple paths, false
shortcuts, target-only clutter and formally ambiguous symmetries. Hidden
correspondences and target expected states exist only in these fixtures.
This is a *synthetic stress suite*, not arbitrary graph generation.
"""
import random
from dataclasses import dataclass
from twm.schema import Atom, World
from twm_v23.types import Demonstration
from twm_v46.data import GraphTask, sample_task

MODES = ('cycle','diamond','shortcuts','decoy_cycle','target_clutter',
         'hybrid','broken_cycle','ambiguous_cycle',
         'homogeneous','homogeneous_cycle','homogeneous_diamond','shared_reuse')

def graph_shift_task(rng: random.Random, mode='cycle', depth=4, arity=2,
                     distractors=4, noise_edits=True, effects=1):
    if mode not in MODES:
        raise ValueError(f'unknown shift: {mode}')
    if depth < 2: raise ValueError('graph shift needs >= 2 links')
    neg = 'broken' if mode == 'broken_cycle' else 'ambiguous' if mode == 'ambiguous_cycle' else 'valid'
    t=sample_task(rng, depth=depth, arity=arity, distractors=distractors,
                  noise_edits=noise_edits, effects=effects, mode=neg)
    source_chain=list(t.source_to_target)
    target_chain=[t.source_to_target[s] for s in source_chain]
    src=t.demo.before
    dst=t.target
    src_facts=set(src.facts)
    dst_facts=set(dst.facts)
    src_entities=dict(src.entities)
    dst_entities=dict(dst.entities)
    tok=f'v48_{rng.getrandbits(48):012x}'
    extras=[]
    def emit(pred, source_args, target_args, destination_only=False):
        if not destination_only:src_facts.add(Atom(pred,tuple(source_args)))
        dst_facts.add(Atom(pred,tuple(target_args)))
    def add_fork(tag):
        # Second, consistent route to the SAME endpoint, via NEW unknown nodes.
        sp=f's_fork_{tok}_{tag}';tp=f't_fork_{tok}_{tag}'
        src_entities[sp]='item';dst_entities[tp]='item'
        p0=f'{tag}_a_{tok}'; p1=f'{tag}_b_{tok}'
        emit(p0,(source_chain[0],sp),(target_chain[0],tp))
        emit(p1,(sp,source_chain[-1]),(tp,target_chain[-1]))
        extras.append((sp,tp))
    def add_cycle(tag):
        # Negative broken example: do not accidentally introduce a new
        # shared backedge to the actual endpoint (which would identify it).
        u=(-2 if mode=='broken_cycle' else -1)
        pred=f'{tag}_back_{tok}'
        emit(pred,(source_chain[u],source_chain[0]),
             (target_chain[u],target_chain[0]))
        if mode=='ambiguous_cycle':
            # Preserve a genuine graph automorphism: the target's duplicate
            # causal route must have the same terminal backedge as the first.
            duplicate=[e for e in dst_entities if '_duplicate_' in e]
            dup_end=next((e for e in duplicate if not any(
                e==a.args[0] for a in dst_facts if len(a.args)>=2 and a.pred in
                {q.pred for q in t.demo.before.facts})),None)
            if dup_end is None: raise RuntimeError('missing duplicate terminal')
            dst_facts.add(Atom(pred,(dup_end,target_chain[0])))
    def add_shortcut(tag):
        i=rng.randrange(0,len(source_chain)-2)
        j=rng.randrange(i+2,len(source_chain))
        emit(f'{tag}_skip_{tok}',(source_chain[i],source_chain[j]),
             (target_chain[i],target_chain[j]))
    def add_decoy(tag, target_only=True):
        # Similar-looking misleading route, ending at another 'item' with
        # a different final predicate. No valid matching source path to it.
        mid=f't_decoy_m_{tok}_{tag}';end=f't_decoy_e_{tok}_{tag}'
        dst_entities[mid]='item';dst_entities[end]='item'
        p0=f'{tag}_trap_start_{tok}';p1=f'{tag}_trap_end_{tok}'
        if not target_only:
            sm=f's_decoy_m_{tok}_{tag}';se=f's_decoy_e_{tok}_{tag}'
            src_entities[sm]='item';src_entities[se]='item'
            src_facts.add(Atom(p0,(source_chain[0],sm)))
            src_facts.add(Atom(p1,(sm,se)))
        dst_facts.add(Atom(p0,(target_chain[0],mid)))
        dst_facts.add(Atom(f'wrong_{p1}',(mid,end)))
    if mode in ('cycle','decoy_cycle','hybrid','broken_cycle','ambiguous_cycle'):
        add_cycle('circle')
    if mode in ('diamond','hybrid'):
        add_fork('branch')
    if mode in ('shortcuts','hybrid'):
        add_shortcut('detour')
    if mode in ('decoy_cycle','hybrid'):
        add_decoy('false_route')
    if mode in ('target_clutter','hybrid'):
        # Unmatched target-side structures: not present in source support.
        for j in range(3):
            left=f't_noise_{tok}_{j}_a';right=f't_noise_{tok}_{j}_b'
            dst_entities[left]='item';dst_entities[right]='item'
            dst_facts.add(Atom(f'unseen_{tok}_{j}',(left,right)))
            if j:dst_facts.add(Atom(f'cross_{tok}_{j}',(left,target_chain[j%len(target_chain)])))
    if mode.startswith('homogeneous') or mode=='shared_reuse':
        # All backbone edges share one relation name; unlike earlier suites
        # there is NO relation-name encoding of position along the chain.
        spinepreds=set()
        for i in range(depth):
            for atom in src_facts:
                if len(atom.args)==arity and atom.args[0]==source_chain[i] and \
                    atom.args[(2 if arity==4 else arity-1)]==source_chain[i+1]:
                    spinepreds.add(atom.pred)
        homogeneous=f'reused_relation_{tok}'
        def collapse(items):
            return {Atom(homogeneous if a.pred in spinepreds else a.pred,a.args) for a in items}
        src_facts=collapse(src_facts);dst_facts=collapse(dst_facts)
        if mode=='homogeneous_cycle':
            # Same label even for the closing edge: directed homogeneous ring.
            src_facts.add(Atom(homogeneous,(source_chain[-1],source_chain[0])))
            dst_facts.add(Atom(homogeneous,(target_chain[-1],target_chain[0])))
        if mode=='homogeneous_diamond':
            # Competing branch of identical edge signatures, reconverging
            # with the same effect node; no hidden mapping at inference.
            add_fork('independent_branch')
        if mode=='shared_reuse':
            # Add same-label target-only near-matching short dead-end.
            other=f'lookalike_{tok}'
            dst_entities[other]='item'
            dst_facts.add(Atom(homogeneous,(target_chain[0],other)))
    # Re-create support *after* from its change set (unchanged structural edits).
    causal_added=set(t.demo.after.facts)-set(t.demo.before.facts)
    causal_removed=set(t.demo.before.facts)-set(t.demo.after.facts)
    updated_support=World(src_entities,frozenset(src_facts),{})
    updated_after=updated_support.with_facts((src_facts-causal_removed)|causal_added)
    updated_target=World(dst_entities,frozenset(dst_facts),{})
    expected_add=set(t.expected.facts)-set(t.target.facts)
    expected_del=set(t.target.facts)-set(t.expected.facts)
    updated_expected=updated_target.with_facts((dst_facts-expected_del)|expected_add)
    return GraphTask(Demonstration(updated_support,t.demo.action,updated_after),
                     updated_target,t.action,updated_expected,t.source_to_target,
                     t.causal_edits,t.depth,t.arity,neg)
