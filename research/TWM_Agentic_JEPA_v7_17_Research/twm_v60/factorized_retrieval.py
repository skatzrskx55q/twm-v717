"""TWM v6.0: candidate discovery for *independent* positive constraints.

Not a symbolic transition engine: no rule precondition truth is computed and no
rule effects are executed. This component scans observed facts by structural
arity/argument positions, optionally uses already-known action parameters to
bound the search, and proposes role IDs. It deliberately ignores predicate
identity. The trained v5.8 PairVerifier then scores complete bindings and the
v5.6 neural FinalFactModel computes next-state facts.

For two independent variables, the cross product of the *eligible domains* is
in general necessary: when k keys and d doors are independently eligible,
there are k*d potentially valid effects. We NEVER claim to eliminate that
information-theoretic lower bound. A capacity overflow raises instead of
silently dropping true pairs.

Syntactic completeness for supported positive conjunctive PairRule: assuming
all world facts are present and no capacity error, each actually satisfied
binding is present among seeds. It does NOT imply neural screening recall.
"""
from dataclasses import dataclass
from itertools import product
import torch
from twm_v56.pair_world import validate_pair
from twm_v57.sparse_inference import build_sparse_pair_query
from twm_v56.inference import predict_query
from twm_v58.pair_verifier import score_pairs
from twm_v59.edge_retrieval import seed_pairs, CandidateCapacityExceeded, UnsupportedSparseBinding


@dataclass(frozen=True)
class FactorizedStats:
    strategy: str
    examined_fact_clause_pairs: int
    role_domain_sizes: tuple[int,int]
    seed_pairs: int
    n_square_baseline: int


def factorized_seeds(world, action, *, max_scans=60000, max_pairs=10000,
                     max_facts=10000):
    """List all structural seeds without checking predicate or full rule truth.

    Prefer the v5.9 shared-role relation anchor if one exists. Otherwise
    build one candidate domain per role from observed facts at its positions.
    Intersect per-clause domains (positive conjunction is assumed). Fixed
    action participants may be used as syntactic anchors; this is not a
    decision on whether a condition holds (the predicate is ignored).
    """
    r=validate_pair(world, action)
    if min(max_scans,max_pairs,max_facts)<1:
        raise ValueError('Positive search capacities required')
    if len(world.facts)>max_facts:
        raise CandidateCapacityExceeded('Fact count exceeds capacity')
    if any(all(role in cond.args for role in r.free_vars) for cond in r.conditions):
        seeds,info=seed_pairs(world,action,max_seeds=max_pairs,
                             max_fact_scans=max_scans)
        return seeds,FactorizedStats('observed_joint_anchor',info.facts_scanned,
                     (len(set(x for x,_ in seeds)),len(set(y for _,y in seeds))),
                     len(seeds),len(world.entities)**2)

    facts=tuple(sorted(world.facts))
    if len(facts)*len(r.conditions)>max_scans:
        raise CandidateCapacityExceeded('Structural scan capacity exceeded')
    fixed=dict(zip(r.params,action.args))
    domain_list=[]
    for free in r.free_vars:
        by_clause=[]
        for c in r.conditions:
            if free not in c.args:continue
            positions=[i for i,var in enumerate(c.args) if var==free]
            admissible=set()
            for fact in facts:
                if len(fact.args)!=len(c.args):continue
                # Only structural identity to action participants, NOT predicate
                # matching or a full-rule application decision.
                if any(fact.args[i]!=fixed[var] for i,var in enumerate(c.args)
                       if var in fixed):continue
                for i in positions:
                    val=fact.args[i]
                    if all(fact.args[j]==val for j in positions):
                        admissible.add(val)
            by_clause.append(admissible)
        if not by_clause:
            raise UnsupportedSparseBinding('Unconstrained free variable')
        domain_list.append(set.intersection(*by_clause))
    d0,d1=(tuple(sorted(d)) for d in domain_list)
    size=len(d0)*len(d1)
    if size>max_pairs:
        raise CandidateCapacityExceeded(
            f'Independent role product has {size} pairs; capacity {max_pairs}; no truncation')
    seeds=tuple(product(d0,d1))
    return seeds,FactorizedStats('factorized_independent_roles',
           len(facts)*len(r.conditions),(len(d0),len(d1)),size,
           len(world.entities)**2)


def select_factorized_pairs(verifier,world,action,*,score_threshold=0.,
                            max_scans=60000,max_pairs=10000,max_facts=10000,
                            max_screened=10000,uncertainty_margin=0.,
                            max_uncertain=0,fallback='single'):
    seeds,stats=factorized_seeds(world,action,max_scans=max_scans,
                                max_pairs=max_pairs,max_facts=max_facts)
    if len(seeds)>max_screened:
        raise CandidateCapacityExceeded('Neural screen capacity exceeded')
    scores=score_pairs(verifier,world,action,seeds) if seeds else torch.empty(0)
    chosen=[p for p,s in zip(seeds,scores) if float(s)>=score_threshold]
    uncertain=sum(abs(float(s)-score_threshold)<=uncertainty_margin for s in scores)
    if uncertainty_margin>0 and uncertain>max_uncertain:
        raise UnsupportedSparseBinding('Uncertain neural scores: explicit abstention')
    fallback_used=False
    if not chosen:
        if fallback!='single':
            raise UnsupportedSparseBinding('No neural-positive candidate: explicit abstention')
        if len(seeds):chosen=[seeds[int(scores.argmax().item())]]
        else:
            ids=tuple(sorted(world.entities))
            if not ids:raise UnsupportedSparseBinding('Empty world')
            chosen=[(ids[0],ids[0])]
        fallback_used=True
    return tuple(chosen),{
       'candidate_strategy':stats.strategy,
       'scanned_fact_clauses':stats.examined_fact_clause_pairs,
       'role_domain_sizes':stats.role_domain_sizes,
       'structural_seed_pairs':stats.seed_pairs,
       'screened_pairs':len(seeds),
       'retained_pairs':len(chosen),
       'entity_square_baseline':stats.n_square_baseline,
       'fallback_used':fallback_used,
       'near_threshold':uncertain,
       'score_min':float(scores.min()) if len(scores) else None,
       'score_max':float(scores.max()) if len(scores) else None,
    }


@torch.no_grad()
def predict_factorized(transition,verifier,world,action,**opts):
    selected,meta=select_factorized_pairs(verifier,world,action,**opts)
    result,transition_meta=predict_query(transition,world,
                                        build_sparse_pair_query(world,action,selected))
    transition_meta.update(meta)
    return result,transition_meta
