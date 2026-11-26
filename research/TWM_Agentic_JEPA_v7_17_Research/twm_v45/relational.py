"""Restricted typed-fact observation adapter for v4.5 experiments.

Only encodes explicitly supplied *observed* relations as input factors.
The caller defines which relational atoms matter; no rule evaluation, graph
search, object alignment, action effects or next-state transitions are computed.
This is a bridge to the structured TWM schema, NOT a graph world predictor.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .meta import EvidenceEpisode

@dataclass(frozen=True)
class Atom:
    predicate: str
    arguments: tuple[str,...]

    def renamed(self, mapping:dict[str,str]) -> 'Atom':
        return Atom(self.predicate,tuple(mapping.get(x,x) for x in self.arguments))

@dataclass(frozen=True)
class RecordedObservation:
    facts: frozenset[Atom]
    measured_outcome: int  # actual external measurement: +1 / -1

class RelationalFactorView:
    def __init__(self,condition_atoms:tuple[Atom,...]):
        if not (2<=len(condition_atoms)<=10) or len(set(condition_atoms))!=len(condition_atoms):
            raise ValueError('Need 2..10 unique, explicitly identified relational conditions')
        self.conditions=tuple(condition_atoms)

    def encode_state(self,facts:frozenset[Atom]) -> np.ndarray:
        return np.asarray([1. if atom in facts else -1. for atom in self.conditions],dtype=np.float32)

    def evidence(self,observations:list[RecordedObservation]) -> EvidenceEpisode:
        if len(observations)<3:raise ValueError('At least 3 measured observations')
        if any(item.measured_outcome not in (-1,1) for item in observations):
            raise ValueError('Missing or invalid external outcome')
        states=np.asarray([self.encode_state(o.facts) for o in observations],np.float32)
        outputs=np.asarray([o.measured_outcome for o in observations],np.float32)
        return EvidenceEpisode(states,outputs)

    def renamed(self,mapping:dict[str,str]) -> 'RelationalFactorView':
        return RelationalFactorView(tuple(atom.renamed(mapping) for atom in self.conditions))
