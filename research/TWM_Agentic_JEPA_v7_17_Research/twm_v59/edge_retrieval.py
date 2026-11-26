"""Non-Cartesian observed-relation-seeded retrieval for two-free-variable TWM.

IMPORTANT: This is a restricted structural retrieval proposal, NOT neural
understanding of arbitrary rules. It scans observed facts at the slots of
conditions which mention both free variables. It does NOT evaluate entire
conditions, does NOT instantiate effects, and imports no reference simulator.
The pretrained neural PairVerifier judges whole bindings; the frozen neural
FinalFactModel decides any state changes.

All supplied fact tuples may propose bindings (regardless of predicate); the
rule's *argument positions* are used purely to construct candidate addresses.
No N*N cartesian candidate product is constructed in this inference module.
If no condition jointly mentions the two free variables, this algorithm
explicitly ABSTAINS, rather than silently pretending to be complete.

The worst-case work is O(#clauses * #observed facts + #seeded pairs * matcher
cost), plus expensive transition evaluation. Dense graphs are still quadratic
in the number of entities because they contain quadratic input/output facts.
"""
from dataclasses import dataclass
from typing import Any
import torch
from twm_v56.pair_world import validate_pair
from twm_v57.sparse_inference import build_sparse_pair_query
from twm_v56.inference import predict_query
from twm_v58.pair_verifier import score_pairs


class UnsupportedSparseBinding(ValueError):
    """Input requires a structural form that sparse edge retrieval cannot cover."""


class CandidateCapacityExceeded(ValueError):
    """Candidate or structural input exceeds explicit research limits."""


@dataclass(frozen=True)
class SparseIndexStats:
    facts_scanned: int
    source_clauses: int
    evidence_seed_events: int
    unique_seed_pairs: int
    entity_square_baseline: int


def seed_pairs(world,action,*,max_seeds=10000,max_fact_scans=50000):
    """Generate pairs from existing relation tuples with both free roles.

    We use no complete rule predicate check. A fact of the right arity can
    propose a binding whether or not its predicate matches. This ensures
    syntax-level retrieval cannot silently assert rule applicability.

    Does not support implicit cartesian joins; explicit refusal when no
    joint-role condition exists or when index limits are exceeded.
    """
    rule=validate_pair(world,action)
    if max_seeds<1 or max_fact_scans<1:
        raise ValueError('positive retrieval capacities required')
    clauses=[]
    for clause in rule.conditions:
        if all(v in clause.args for v in rule.free_vars):
            clauses.append((clause.args.index(rule.free_vars[0]),
                            clause.args.index(rule.free_vars[1]),len(clause.args)))
    if not clauses:
        raise UnsupportedSparseBinding('No positive joint-role relation anchor; sparse retrieval abstains')
    facts=tuple(sorted(world.facts))
    if len(clauses)*len(facts)>max_fact_scans:
        raise CandidateCapacityExceeded('Structural fact scan capacity exceeded')
    pairs=set();events=0
    for pos0,pos1,arity in clauses:
        for fact in facts:
            if len(fact.args)!=arity:
                continue
            events+=1
            pairs.add((fact.args[pos0],fact.args[pos1]))
            if len(pairs)>max_seeds:
                raise CandidateCapacityExceeded('Sparse observed-pair capacity exceeded; no truncation')
    out=tuple(sorted(pairs))
    return out,SparseIndexStats(len(facts)*len(clauses),len(clauses),events,
                                len(out),len(world.entities)**2)


def select_sparse_pairs(verifier,world,action,*,score_threshold=0.0,
                        max_seed_pairs=10000,max_fact_scans=50000,
                        max_screened=10000,uncertainty_margin=0.,max_uncertain=0,
                        fallback='single'):
    """Neurally select from observed-pair candidates, with explicit limits.

    A fallback binding goes to the neural final-state model when no observed
    seed is eligible. It is NOT an oracle no-op. This is heuristic, not a proof
    of absence of effects; the caller sees a `fallback` metadata flag.
    """
    pairs,stats=seed_pairs(world,action,max_seeds=max_seed_pairs,
                            max_fact_scans=max_fact_scans)
    if len(pairs)>max_screened:
        raise CandidateCapacityExceeded('Neural pair scoring capacity exceeded')
    if pairs:
        scores=score_pairs(verifier,world,action,pairs)
        keep=[p for p,z in zip(pairs,scores) if float(z)>=score_threshold]
        uncertain=sum(abs(float(z)-score_threshold)<=uncertainty_margin for z in scores)
        if uncertainty_margin>0 and uncertain>max_uncertain:
            raise UnsupportedSparseBinding('Neural pair-score uncertainty abstention')
    else:
        scores=torch.empty(0);keep=[];uncertain=0
    fallback_used=False
    if not keep:
        if fallback!='single':
            raise UnsupportedSparseBinding('No positive seed pair: explicit abstention')
        if pairs:
            keep=[pairs[int(scores.argmax().item())]]
        else:
            # Unconditional neutral address; the network, not this fallback,
            # determines no-op or edits. Never an inferred valid pair.
            e=tuple(sorted(world.entities))
            if not e:raise UnsupportedSparseBinding('Empty entity universe')
            keep=[(e[0],e[0])]
        fallback_used=True
    info={
      'candidate_strategy':'observed_relation_seeds',
      'facts_scanned':stats.facts_scanned,
      'anchor_clauses':stats.source_clauses,
      'seed_events':stats.evidence_seed_events,
      'screened_pairs':stats.unique_seed_pairs,
      'retained_pairs':len(keep),
      'entity_square_baseline':stats.entity_square_baseline,
      'fallback_used':fallback_used,
      'near_threshold':uncertain,
      'max_joint_score':float(scores.max()) if len(scores) else None,
      'min_joint_score':float(scores.min()) if len(scores) else None,
    }
    return tuple(keep),info


@torch.no_grad()
def predict_sparse_edges(transition,verifier,world,action,**options):
    bindings,meta=select_sparse_pairs(verifier,world,action,**options)
    q=build_sparse_pair_query(world,action,bindings)
    out,model_meta=predict_query(transition,world,q)
    model_meta.update(meta)
    return out,model_meta
