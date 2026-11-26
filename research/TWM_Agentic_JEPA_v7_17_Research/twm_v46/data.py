"""Synthetic benchmark construction. Training/evaluation ONLY; forbidden to import at inference.

Synthetic truth correspondence is used as a supervised LABEL, and never supplied
by transition_predict. Names and relation labels are randomly permuted per task.
"""
from dataclasses import dataclass
import random
from twm.schema import Atom, Action, World
from twm_v23.types import Demonstration

@dataclass
class GraphTask:
    demo: Demonstration
    target: World
    action: Action
    expected: World
    source_to_target: dict
    causal_edits: frozenset
    depth: int
    arity: int
    mode: str


def sample_task(rng, depth=2, arity=2, distractors=3, noise_edits=True,
                mode='valid', effects=2, same_types=True, decoy=False):
    """Generate matched, renamed relational corridors, with off-path clutter.

    The graph is a *controlled synthetic family*, NOT representative of arbitrary
    worlds or arbitrary laws. Effects are placed at a terminal node, which is
    unseen by the model in the target before action (for additions).
    """
    if depth < 1 or arity not in (2,3,4): raise ValueError('depth >=1; arity 2..4')
    if mode not in ('valid','broken','ambiguous','mismatched'): raise ValueError(mode)
    # Rename IDs and relation names per world, removing fixed-symbol shortcuts.
    token=f'{rng.getrandbits(32):08x}'
    preds=[f'p_{token}_{i}_{rng.randrange(1000)}' for i in range(depth)]
    rng.shuffle(preds)
    effect_preds=[f'change_{rng.getrandbits(30)}' for _ in range(effects)]
    actionname=f'action_{rng.getrandbits(20)}'

    def build(prefix, broken=False, extra_match=False):
        chain=[f'{prefix}_{rng.getrandbits(32):08x}' for _ in range(depth+1)]
        side=[f'{prefix}_{rng.getrandbits(32):08x}' for _ in range(max(3,distractors)+depth*(arity-2))]
        typ={e: ('item' if same_types else f'chain_{j%2}') for j,e in enumerate(chain)}
        typ.update({e:'aux' for e in side})
        facts=set(); sideptr=0
        for i in range(depth):
            tgt=chain[i+1]
            if broken and i==depth-1:
                tgt=side[sideptr]; sideptr+=1
            if arity==2: args=(chain[i],tgt)
            elif arity==3:
                args=(chain[i],side[sideptr],tgt); sideptr+=1
            else:
                args=(chain[i],side[sideptr],tgt,side[sideptr+1]); sideptr+=2
            relation_name=(f'mismatch_{token}_{i}' if broken is False and prefix=='query' and mode=='mismatched' and i==depth-1 else preds[i])
            facts.add(Atom(relation_name,args))
        if decoy and prefix=='query':
            # A competing branch has exactly the same first L-1 signatures,
            # but a DIFFERENT final edge label. Correct target remains unique.
            alt=[chain[0]]+[f'{prefix}_decoy_{rng.getrandbits(28):08x}' for _ in range(depth)]
            typ.update({e:'item' for e in alt[1:]})
            for i in range(depth):
                q=preds[i] if i<depth-1 else f'wrong_final_{token}'
                if arity==2: args=(alt[i],alt[i+1])
                elif arity==3: args=(alt[i],side[-1],alt[i+1])
                else: args=(alt[i],side[-1],alt[i+1],side[-2])
                facts.add(Atom(q,args))
        for _ in range(distractors):
            a,b=rng.sample(side,2)
            facts.add(Atom(f'n_{rng.getrandbits(25)}',(a,b)))
        if extra_match:
            # A second identical causal corridor makes evidence ambiguous.
            second=[chain[0]] + [f'{prefix}_duplicate_{rng.getrandbits(28):08x}' for _ in range(depth)]
            typ.update({e:'item' for e in second[1:]})
            for i in range(depth):
                if arity==2:args=(second[i],second[i+1])
                elif arity==3: args=(second[i],side[-1],second[i+1])
                else: args=(second[i],side[-1],second[i+1],side[-2])
                facts.add(Atom(preds[i],args))
        return World(typ,frozenset(facts),{}),chain,side

    source,sc,ss=build('support')
    target,tc,ts=build('query',broken=(mode=='broken'), extra_match=(mode=='ambiguous'))
    demo_action=Action(actionname,(sc[0],))
    action=Action(actionname,(tc[0],))
    addition=[];removal=[]
    # Target pre-existing fact for genuine removal (world facts not candidate lists).
    if effects>=2:
        source=source.with_facts(set(source.facts)|{Atom(effect_preds[1],(sc[-1],))})
        target=target.with_facts(set(target.facts)|{Atom(effect_preds[1],(tc[-1],))})
    for k,p in enumerate(effect_preds):
        atom=Atom(p,(sc[-1],)) if k%2==0 else Atom(p,(sc[-1],))
        if k%2==0: addition.append(atom)
        else: removal.append(atom)
    after_facts=(set(source.facts)-set(removal))|set(addition)
    causal=set(addition+removal)
    if noise_edits:
        nuisance=Atom(f'incidental_{rng.getrandbits(30)}',(ss[-1],))
        after_facts.add(nuisance)
    demo=Demonstration(source,demo_action,source.with_facts(after_facts))
    expected=target.copy()
    if mode=='valid':
        expected=target.with_facts((set(target.facts)-{Atom(effect_preds[k],(tc[-1],)) for k in range(1,effects,2)})|
                                   {Atom(effect_preds[k],(tc[-1],)) for k in range(0,effects,2)})
    # Mode broken has NO defined transferable effect. We label expected unchanged
    # for *abstention* tests, not as a claim that the real-world action fails.
    alignment={s:t for s,t in zip(sc,tc)}
    return GraphTask(demo,target,action,expected,alignment,frozenset(causal),depth,arity,mode)
