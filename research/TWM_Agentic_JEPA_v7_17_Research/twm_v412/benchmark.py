"""Evaluation only: external source and target synthetic interventions.

Counts both sides against the SAME total probe budget. Target heldout context
may never be probed; source heldout may be probed (necessary for assessing a
previously unknown source gate). No oracle profile enters inference.
"""
import argparse,hashlib,json,random,time
from collections import Counter
from pathlib import Path
import torch
from twm_v410.data import make_task,observe
from twm_v410.model import CONTEXTS,ProbeRequest
from twm_v49.model import load as graph_load
from .model import JointDiscoverySession,CrossObservation,CrossProbeRequest,load

def fair_rng(seed,category,case,request,rep):
    key=f'{seed}|{category}|{case}|{request.side}|{request.relation}|{request.context}|{rep}'
    return random.Random(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8],'big'))

def external_measurement(task,request,noise,rng):
    inner=ProbeRequest(request.relation,request.context)
    if request.side=='source':
        obs=observe(task.demo.before,task.demo.action.args[0],
                    task.hidden_source_profiles,inner,noise=noise,rng=rng)
    else:
        obs=task.observe_target(inner,noise=noise,rng=rng)
    return CrossObservation(request.side,obs)

def evaluate(seed=41271,cases=10,budget=28,noise=.05,out=None,verbose=True):
    torch.set_num_threads(1)
    net=load();_,graph=graph_load(hops=18)
    rng=random.Random(seed)
    categories=[('matched2',2,2,'matched'),('matched3',3,2,'matched'),
                ('arity4',3,4,'matched'),('novel3',3,2,'novel')]
    policies=('joint_neural','joint_symbolic','balanced_fixed','uniform_symbolic')
    result={};start=time.perf_counter()
    for category,n,arity,kind in categories:
        metrics={m:Counter() for m in policies}
        for i in range(cases):
            task=make_task(rng,n,arity,kind)
            at=tuple(c for c in CONTEXTS if c!=task.heldout_context)
            for method in policies:
                session=JointDiscoverySession(net,task.demo,task.target,task.action)
                seen=Counter()
                fixed_contexts=list(at)
                random.Random(seed*23+i*41+sum(map(ord,category))).shuffle(fixed_contexts)
                fixed=[CrossProbeRequest('source',session.source_main,task.heldout_context)]*2
                for ctx in fixed_contexts:
                    fixed.extend(CrossProbeRequest('source',rel,ctx) for rel in session.source_relations)
                    fixed.extend(CrossProbeRequest('target',rel,ctx) for rel in session.relations)
                for trial in range(budget):
                    req=(session.plan(CONTEXTS,at,
                        policy=('uniform' if method=='uniform_symbolic' else 'joint'),
                        holdout_source=task.heldout_context) if method!='balanced_fixed' else None)
                    if method=='balanced_fixed':
                        req=fixed[trial] if trial<len(fixed) else None
                    if req is None:break
                    replicate=seen[(req.side,req.relation,req.context)];seen[(req.side,req.relation,req.context)]+=1
                    obs=external_measurement(task,req,noise,
                              fair_rng(seed,category,i,req,replicate))
                    session.update(obs)
                decision=session.predict(graph,task.heldout_context,
                                         neural_gate=method=='joint_neural')
                correct=((decision.status=='abstained' and decision.world.facts==task.target.facts)
                         if kind=='novel' else
                         (decision.status=='predicted' and decision.world.facts==task.expected.facts))
                stats=metrics[method]
                stats['correct']+=int(correct)
                stats['predicted']+=int(decision.status=='predicted')
                stats['abstained']+=int(decision.status=='abstained')
                stats['source_probes']+=sum(req[0]=='source' for req in session.probe_history)
                stats['target_probes']+=sum(req[0]=='target' for req in session.probe_history)
                stats['source_distinct']+=sum(sum(bool(v) for v in x.values()) for x in session.measurements['source'].values())
                stats['target_distinct']+=sum(sum(bool(v) for v in x.values()) for x in session.measurements['target'].values())
                if kind=='novel' and decision.status=='predicted':stats['unsafe_novel_transfer']+=1
        result[category]={'worlds':cases,'category':kind,'methods':{m:dict(v) for m,v in metrics.items()}}
        if verbose:print(category,{m:f'{metrics[m]["correct"]}/{cases}' for m in policies},flush=True)
    report={'version':'v4.12','seed':seed,'cases_per_category':cases,'total_budget_both_worlds':budget,
            'noise':noise,'categories':result,'elapsed_seconds':round(time.perf_counter()-start,2),
            'source_profiles_complete_at_start':False,'source_truth_access_in_inference':False,
            'target_heldout_experiment_forbidden':True,
            'note':'neural gate versus same exact joint Bayesian posterior and experiment planner; source and target share single fixed budget'}
    if out:
        p=Path(out);p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=41271)
    p.add_argument('--cases',type=int,default=10)
    p.add_argument('--budget',type=int,default=28)
    p.add_argument('--noise',type=float,default=.05)
    p.add_argument('--out',default='experiments/v412/benchmark_a.json')
    a=p.parse_args();evaluate(a.seed,a.cases,a.budget,a.noise,a.out)
