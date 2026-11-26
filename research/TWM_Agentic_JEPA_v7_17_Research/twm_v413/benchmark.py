"""Independent synthetic-only evaluation; never imported by v4.13 inference.

No target-heldout probes. Both worlds share one budget. True programs are held
only in synthetic task data.py. Counterfactual source-heldout may additionally
be inaccessible, testing actual generalization vs measured-condition lookup.
"""
import argparse,hashlib,json,random,time
from collections import Counter
from pathlib import Path
import torch
from twm_v410.model import CONTEXTS
from twm_v412.model import JointDiscoverySession
from twm_v412.benchmark import external_measurement,fair_rng
from twm_v49.model import load as load_graph
from .data import make_program_task
from .model import ProgramDiscoverySession,load

CATEGORIES=(('structured2_source_available',2,2,'structured',True),
 ('structured2_source_hidden',2,2,'structured',False),
 ('structured3_source_hidden',3,2,'structured',False),
 ('four_arity_source_hidden',3,4,'structured',False),
 ('untrained_xor3_hidden',2,2,'xor3',False),
 ('unknown_law',2,2,'novel',False),
 ('two_unknown_laws',3,2,'two_novel',False),
 ('hidden_only_counterexample',2,2,'hidden_counterexample',False))
METHODS=('program_active','program_neural_veto','program_symbolic','program_uniform','v412_independent')

def run(seed=41371,cases=30,budget=36,noise=.05,out=None,verbose=True):
    torch.set_num_threads(1)
    model=load();old_model_path=Path('checkpoints/twm_v412_joint.pt')
    from twm_v412.model import load as old_load
    old=old_load(old_model_path)
    _,graph=load_graph(hops=18)
    rng=random.Random(seed)
    results={};start=time.perf_counter()
    for category,n,arity,kind,allow_source_target in CATEGORIES:
        counts={m:Counter() for m in METHODS}
        for case in range(cases):
            task=make_program_task(rng,n,arity,kind)
            target_modes=tuple(c for c in CONTEXTS if c!=task.heldout_context)
            source_modes=CONTEXTS if allow_source_target else target_modes
            for method in METHODS:
                if method=='v412_independent':
                    session=JointDiscoverySession(old,task.demo,task.target,task.action)
                    policy='joint';neural=False
                else:
                    session=ProgramDiscoverySession(model,task.demo,task.target,task.action)
                    policy='uniform' if method=='program_uniform' else 'program'
                    neural=(method=='program_neural_veto')
                seen=Counter()
                for _ in range(budget):
                    if isinstance(session,JointDiscoverySession) and method=='v412_independent':
                        request=session.plan(source_modes,target_modes,policy=policy,
                                holdout_source=task.heldout_context if allow_source_target else None)
                    else:
                        request=session.plan(source_modes,target_modes,policy=policy)
                    if request is None:break
                    rep=seen[(request.side,request.relation,request.context)]
                    seen[(request.side,request.relation,request.context)]+=1
                    obs=external_measurement(task,request,noise,
                         fair_rng(seed,category,case,request,rep))
                    session.update(obs)
                output=session.predict(graph,task.heldout_context,neural_gate=neural)
                expected_status='abstained' if kind in ('novel','two_novel','hidden_counterexample') else 'predicted'
                correct=(output.status==expected_status and
                          output.world.facts==(task.target.facts if expected_status=='abstained' else task.expected.facts))
                record=counts[method]
                record['correct']+=int(correct)
                record[output.status]+=1
                record['unsafe']+=int(expected_status=='abstained' and output.status=='predicted')
                record['source_probes']+=sum(side=='source' for side,*_ in session.probe_history)
                record['target_probes']+=sum(side=='target' for side,*_ in session.probe_history)
                if output.status=='abstained':record[output.diagnostic.get('reason','unknown')]+=1
        results[category]={'worlds':cases,'kind':kind,'source_heldout_available':allow_source_target,
                     'methods':{m:dict(counts[m]) for m in METHODS}}
        if verbose:
            print(category,{m:f'{counts[m]["correct"]}/{cases}' for m in METHODS},flush=True)
    result={'version':'v4.13','seed':seed,'cases_per_category':cases,'budget_both_worlds':budget,
          'noise':noise,'categories':results,'seconds':round(time.perf_counter()-start,2),
          'target_hidden_context_never_measured':True,'source_hidden_context_optional':True,
          'simulator_not_imported_by_inference':True,
          'note':'restricted grammar and 3 Boolean contexts; symbolic program baseline shares EXACT program posterior and planner, neural gate only vetoes'}
    if out:
        p=Path(out);p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=41371)
    p.add_argument('--cases',type=int,default=30)
    p.add_argument('--budget',type=int,default=36)
    p.add_argument('--noise',type=float,default=.05)
    p.add_argument('--out',default='experiments/v413/benchmark_a.json')
    a=p.parse_args();run(a.seed,a.cases,a.budget,a.noise,a.out)
