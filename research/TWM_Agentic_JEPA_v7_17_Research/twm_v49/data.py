"""TRAINING/EVALUATION ONLY. Truth maps never imported by inference."""
import random
from dataclasses import dataclass
from twm.schema import Atom,World
from twm_v23.types import Demonstration
from twm_v48.data import graph_shift_task

@dataclass
class ShiftedNamesTask:
    demo: Demonstration
    target: World
    action: object
    expected: World
    true_predicate_map: dict # labels ONLY
    mode: str
    original: object


def renamed_task(rng, mode='cycle', depth=5, arity=2, effects=1, noise_edits=True):
    t=graph_shift_task(rng,mode,depth=depth,arity=arity,effects=effects,
                       noise_edits=noise_edits,distractors=4)
    support_graph={(a.pred,len(a.args)) for a in t.demo.before.facts if len(a.args)>=2}
    target_graph={(a.pred,len(a.args)) for a in t.target.facts if len(a.args)>=2}
    # Only relations used to describe world geometry are renamed; observed
    # unary outcome predicates keep their output vocabulary (explicit limit).
    names={p:f'target_relation_{rng.getrandbits(64):016x}_{i}'
           for i,p in enumerate(sorted({q for q,_ in target_graph}))}
    def tr(w):return World(dict(w.entities),frozenset(
        Atom(names.get(a.pred,a.pred),a.args) if len(a.args)>=2 else a
        for a in w.facts),dict(w.rules))
    truth={(p,a): (names[p],a) for (p,a) in support_graph&target_graph}
    return ShiftedNamesTask(t.demo,tr(t.target),t.action,tr(t.expected),truth,t.mode,t)
