"""Reproducible paired-policy experiments on unseen synthetic target worlds.

Oracle data are read only by the evaluator and external observe_target().
Each strategy shares the same target world and total probe budget. Outcomes for
identical (relation,context,replicate) calls are paired with identical RNG seeds.
"""
import argparse,hashlib,json,random,time
from collections import Counter
from pathlib import Path
import torch
from twm_v410.data import make_task
from twm_v410.model import BehavioralSession,CONTEXTS,ProbeRequest,load as old_load
from twm_v411.model import RepairSession,load as new_load
from twm_v49.model import load as graph_load
from twm_v410.benchmark import predict_given_relation


def independent_rng(seed,category,taskidx,request,replicate):
    token=f'{seed}:{category}:{taskidx}:{request.relation}:{request.context}:{replicate}'
    val=int.from_bytes(hashlib.sha256(token.encode()).digest()[:8],'big')
    return random.Random(val)


def evaluate(seed=41171,cases=35,budget=12,noise=.05,out=None,verbose=True):
    torch.set_num_threads(1)
    rng=random.Random(seed)
    scorer=new_load();oldscorer=old_load()
    _,graph=graph_load(hops=18)
    categories=[('matched_2',2,2,'matched'),('matched_3',3,2,'matched'),
                ('arity4',3,4,'matched'),('four_candidates',4,2,'matched'),
                ('novel_3',3,2,'novel')]
    report={}
    start=time.perf_counter()
    policies=('neural_falsify','symbolic_falsify','bayes_random',
              'bayes_unique','v410_unique')
    for category,n,arity,kind in categories:
        metrics={p:Counter() for p in policies}
        for i in range(cases):
            task=make_task(rng,n,arity,kind)
            available=tuple(ctx for ctx in CONTEXTS if ctx!=task.heldout_context)
            # Distinct local RNG per strategy; world/order are identical.
            for policy in policies:
                control=policy=='v410_unique'
                session=(BehavioralSession(oldscorer,task.demo,task.source_observations,task.target,task.action)
                         if control else RepairSession(scorer,task.demo,task.source_observations,task.target,task.action))
                randomizer=random.Random(seed*343+17*i+len(policy)*199+sum(map(ord,category)))
                seen=Counter()
                for trial in range(budget):
                    if policy in ('neural_falsify','symbolic_falsify'):
                        req=session.plan(available,policy='falsify',allow_repeats=True)
                    elif policy=='v410_unique':
                        req=session.plan(available)
                    else:
                        opts=[(rel,ctx) for rel in session.target_links for ctx in available
                              if policy=='bayes_random' or not seen[(rel,ctx)]]
                        req=ProbeRequest(*randomizer.choice(opts)) if opts else None
                    if req is None:break
                    replicate=seen[(req.relation,req.context)]
                    seen[(req.relation,req.context)]+=1
                    obs=task.observe_target(req,noise=noise,
                          rng=independent_rng(seed,category,i,req,replicate))
                    session.update(obs)
                if control:
                    result=session.predict(graph,task.heldout_context)
                else:
                    result=session.predict(graph,task.heldout_context,
                                           neural_gate=(policy=='neural_falsify'))
                success=(result.status=='abstained' and result.world.facts==task.target.facts
                         if kind=='novel' else result.status=='predicted' and result.world.facts==task.expected.facts)
                metrics[policy]['correct']+=int(success)
                metrics[policy]['predicted']+=int(result.status=='predicted')
                metrics[policy]['abstained']+=int(result.status=='abstained')
                metrics[policy]['probe_total']+=len(session.probe_history)
                metrics[policy]['unique_sites']+=len(seen)
                if kind=='novel' and result.status=='predicted':metrics[policy]['unsafe_novel_transfer']+=1
        report[category]={'worlds':cases,'type':kind,'methods':{k:dict(v) for k,v in metrics.items()}}
        if verbose:print(category,{k:f"{v['correct']}/{cases}" for k,v in metrics.items()},flush=True)
    results={'version':'v4.11','seed':seed,'cases_per_category':cases,'budget':budget,
             'noise':noise,'categories':report,'elapsed_seconds':round(time.perf_counter()-start,2),
             'new_prediction_truth_access':False,'heldout_probe_forbidden':True,
             'assumed_error_rate':.06,'source_profiles_measured_8_contexts_per_link':True,
             'note':'The strong symbolic_falsify baseline shares the same exact Bayesian policy and posterior, with the neural reliability gate disabled.'}
    if out:
        path=Path(out);path.parent.mkdir(exist_ok=True,parents=True)
        path.write_text(json.dumps(results,indent=2,ensure_ascii=False),encoding='utf8')
    return results

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,default=41171)
    parser.add_argument('--cases',type=int,default=35)
    parser.add_argument('--budget',type=int,default=12)
    parser.add_argument('--noise',type=float,default=.05)
    parser.add_argument('--out',default='experiments/v411/benchmark_a.json')
    args=parser.parse_args()
    evaluate(args.seed,args.cases,args.budget,args.noise,args.out)
