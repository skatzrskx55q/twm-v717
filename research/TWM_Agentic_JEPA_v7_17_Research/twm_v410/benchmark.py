"""Independent worlds: behavior mapping vs structural and symbolic controls.

No target truth map or expected state is passed into an inference session.
Only the synthetic *environment* answers proposed probe requests.
"""
import argparse,random,json,time,hashlib
from pathlib import Path
import torch
from .data import make_task
from .model import BehavioralSession,load,CONTEXTS
from twm_v49.model import load as load_v49,transition_predict as structural_predict
from twm_v47.model import transition_predict as graph_predict
from twm.schema import Atom

# Strong observed-data symbolic control: exact mismatch elimination, never
# sees truth tables for target relations. Source patterns are measured.
def symbolic_decision(session):
    main=session.source_profiles[session.source_main]
    cands=[]
    for relation in session.target_links:
        observed=session.target_evidence[relation]
        if len(observed)<session.min_observations:return None
        if all(main[j]==value for j,value in observed.items()):cands.append(relation)
    return cands[0] if len(cands)==1 else None

@torch.no_grad()
def predict_given_relation(session,graph,relation,context):
    if relation is None:return ('abstained',session.target.copy())
    idx=CONTEXTS.index(context)
    if session.source_profiles[session.source_main][idx]==0:return ('unchanged',session.target.copy())
    normalized={Atom(session.source_main,a.args) if a.pred==relation and len(a.args)>=2 else a
                for a in session.target.facts}
    pred=graph_predict(graph,session.demo,session.target.with_facts(normalized),session.action)
    if pred.status!='predicted':return ('abstained',session.target.copy())
    facts=set(session.target.facts)
    for atom,sign in pred.changes:
        if sign>0:facts.add(atom)
        else:facts.discard(atom)
    return ('predicted',session.target.with_facts(facts))

def evaluate(seed=41071,cases=80,budget=10,noise=0.,out=None):
    torch.set_num_threads(1);started=time.perf_counter();rng=random.Random(seed)
    model=load();old,graph=load_v49(hops=18)
    config=[('renamed_2',2,2,'matched'),('renamed_3',3,2,'matched'),
            ('arity3',3,3,'matched'),('arity4',3,4,'matched'),
            ('four_candidates',4,2,'matched'),('novel_semantics',3,2,'novel')]
    ans={}
    for label,n,arity,cat in config:
        scores={k:0 for k in ('neural_active','symbolic_active','structural_only','random_probe_neural')}
        statuses={k:{} for k in scores};matched=0;probes=[];failures=[]
        for i in range(cases):
            task=make_task(rng,relations=n,arity=arity,category=cat)
            available=[ctx for ctx in CONTEXTS if ctx!=task.heldout_context]
            def run(policy):
                session=BehavioralSession(model,task.demo,task.source_observations,task.target,task.action)
                local_rng=random.Random(seed*1771+i*29)
                for j in range(budget):
                    options=[(rel,ctx) for rel in session.target_links for ctx in available
                             if CONTEXTS.index(ctx) not in session.target_evidence[rel]]
                    if not options:break
                    request=session.plan(available) if policy=='active' else None
                    if request is None and policy=='active':break
                    if policy=='random':
                        r,c=local_rng.choice(options)
                        from .model import ProbeRequest
                        request=ProbeRequest(r,c)
                    measurement_seed=int.from_bytes(hashlib.sha256(
                        f'{seed}:{label}:{i}:{request.relation}:{request.context}'.encode()
                    ).digest()[:8],'big')
                    session.update(task.observe_target(request,noise=noise,
                                                       rng=random.Random(measurement_seed)))
                return session
            act=run('active')
            other=run('random')
            p=act.predict(graph,task.heldout_context)
            sp=symbolic_decision(act)
            sy_status,sy_world=predict_given_relation(act,graph,sp,task.heldout_context)
            structural=structural_predict(old,graph,task.demo,task.target,task.action)
            ran=other.predict(graph,task.heldout_context)
            outputs={'neural_active':(p.status,p.world),
                     'symbolic_active':(sy_status,sy_world),
                     'structural_only':(structural.status,structural.world),
                     'random_probe_neural':(ran.status,ran.world)}
            for key,(status,w) in outputs.items():
                success=(status=='abstained' and cat=='novel' and w.facts==task.target.facts) if cat=='novel' else (status=='predicted' and w.facts==task.expected.facts)
                scores[key]+=int(success)
                statuses[key][status]=statuses[key].get(status,0)+1
            matched+=int(p.status=='predicted') if cat=='matched' else int(p.status=='abstained')
            probes.append(len(act.probe_history))
            if len(failures)<4 and ((cat=='matched' and p.status!='predicted') or (cat=='novel' and p.status!='abstained')):
                failures.append({'case':i,'status':p.status,'diagnostic':p.diagnostic})
        ans[label]={'cases':cases,'relation_count':n,'arity':arity,'category':cat,
                    'correct':scores,'statuses':statuses,'mean_active_probes':round(sum(probes)/cases,2),
                    'neural_failures_sample':failures}
        print(label,{k:f'{v}/{cases}' for k,v in scores.items()},'mean probes',round(sum(probes)/cases,2),flush=True)
    report={'version':'4.10','seed':seed,'cases_per_category':cases,'budget':budget,'noise':noise,
            'conditions':ans,'elapsed_seconds':round(time.perf_counter()-started,2),
            'inference_truth_access':False,
            'important':'A named relation can be experimentally activated in the target; source has complete 8-context behavior; target holdout excluded from probing. This is not arbitrary-world causal discovery.'}
    if out:
        path=Path(out);path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf8')
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=41071)
    p.add_argument('--cases',type=int,default=80);p.add_argument('--budget',type=int,default=10)
    p.add_argument('--noise',type=float,default=0.)
    p.add_argument('--out',default='experiments/v410/benchmark_a.json')
    q=p.parse_args();evaluate(q.seed,q.cases,q.budget,q.noise,q.out)
