"""Optional experiment suggestion for v4.1, never executes an action in inference.

This is a kernel-posterior-variance heuristic, NOT a trained planner, and it
can fail for laws outside the inductive bias (e.g. unseen 3-way parity).
"""
from __future__ import annotations
from itertools import product
import numpy as np,torch
from .model import NeuralCompositionalPredictor,MAX_FACTORS

@torch.no_grad()
def propose_probe(model,observations,labels,candidates):
    observations=np.asarray(observations,dtype=np.float32)
    labels=np.asarray(labels,dtype=np.float32)
    candidates=np.asarray(candidates,dtype=np.float32)
    if candidates.ndim!=2 or observations.ndim!=2 or candidates.shape[1]!=observations.shape[1]:
        raise ValueError('Condition sizes differ')
    if len(candidates)==0:return None
    n=observations.shape[1]
    if n<2 or n>MAX_FACTORS:raise ValueError('Unsupported number of conditions')
    if not all(np.isin(x,[0,1]).all() for x in (observations,candidates,labels)):
        raise ValueError('Binary data only')
    B=len(candidates);K=len(labels)
    X=np.zeros((B,K,MAX_FACTORS),dtype=np.float32)
    Q=np.zeros((B,MAX_FACTORS),dtype=np.float32)
    X[:,:,:n]=(observations*2-1)[None]
    Q[:,:n]=candidates*2-1
    y=np.tile((labels*2-1)[None],(B,1)).astype(np.float32)
    logits,var,_=model(torch.from_numpy(X),torch.from_numpy(y),torch.ones(B,K),
                       torch.from_numpy(Q),torch.full((B,),n))
    probabilities=logits.sigmoid()
    # Score untested queries, balancing predictive uncertainty and kernel gap.
    entropy=4*probabilities*(1-probabilities)
    score=(entropy+0.5*var/var.max().clamp(min=1e-5)).numpy()
    seen={tuple(r) for r in observations}
    for i,row in enumerate(candidates):
        if tuple(row) in seen:score[i]=-np.inf
    if not np.isfinite(score).any():return None
    ix=int(np.argmax(score))
    return {'query':tuple(int(z) for z in candidates[ix]),'score':float(score[ix]),
            'status':'proposed_experiment_requires_external_measurement'}


def rollout_benchmark(*,model,n_cases=50,seed=41110,n=5,initial=5,budget=5,
                      test_count=8,kind='train'):
    """Common heldout queries for both strategies; oracle used ONLY after choice."""
    from .data import law
    rng=np.random.default_rng(seed)
    all_x=np.asarray(list(product((0,1),repeat=n)),dtype=np.int8)
    results={'active':[],'random':[],'initial':[]}
    for _ in range(n_cases):
        target=law(rng,n,kind)
        perm=rng.permutation(len(all_x))
        test_x=all_x[perm[:test_count]]
        support=all_x[perm[test_count:test_count+initial]]
        pool=all_x[perm[test_count+initial:]]
        if budget>len(pool):raise ValueError('Insufficient unmeasured pool')
        y=np.asarray([target.evaluate(x) for x in support],dtype=np.int8)
        ground=np.asarray([target.evaluate(x) for x in test_x],dtype=np.int8)
        def score(obs,labels):
            preds=[model.propose(obs,labels,q)['prediction'] for q in test_x]
            return sum(int(z==g) for z,g in zip(preds,ground))/len(ground)
        results['initial'].append(score(support,y))
        for strategy in ('active','random'):
            obs=support.copy();labels=y.copy();available=pool.copy()
            for _i in range(budget):
                if strategy=='active':
                    answer=propose_probe(model,obs,labels,available)
                    chosen=np.asarray(answer['query'],dtype=np.int8)
                else:
                    chosen=available[int(rng.integers(len(available)))].copy()
                labels=np.append(labels,target.evaluate(chosen))
                obs=np.vstack([obs,chosen])
                available=available[~np.all(available==chosen,axis=1)]
            results[strategy].append(score(obs,labels))
    import statistics
    return {'cases':n_cases,'seed':seed,'n':n,'initial':initial,'budget':budget,
            'holdout_queries_per_case':test_count,'kind':kind,
            'initial_accuracy':float(np.mean(results['initial'])),
            'active_accuracy':float(np.mean(results['active'])),
            'random_accuracy':float(np.mean(results['random'])),
            'active_better_cases':int(sum(a>b for a,b in zip(results['active'],results['random']))),
            'random_better_cases':int(sum(a<b for a,b in zip(results['active'],results['random']))),
            'tied_cases':int(sum(a==b for a,b in zip(results['active'],results['random'])))}
