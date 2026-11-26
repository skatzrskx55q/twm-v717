"""Reserved-seed heldout audits; expert only used by this evaluation module."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from twm_v63.evaluate import load as load_base,exact_world,score as base_score
from twm_v63.train import make_cases
from twm_v63.teacher import reference_next
from twm_v63.world import REL_MODES,JointLaw,PREDICATES
from twm_v65.scenarios import contrastive_cases
from twm_v66.train import boundary_cases
from twm_v61.scenarios import sample
from twm_v61.world import NumericAction,NumericLaw,OPS,validate,permute
from twm_v63.inference import predict as predict_base
from .model import CoupledTransition
from .inference import predict


def load(path):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    base=load_base(ck['base_parent'])
    m=CoupledTransition(base,width=ck['width']);m.load_state_dict(ck['state_dict'])
    return m.eval()


def score(model,cases,prediction):
    d={'exact':0,'total':len(cases),'numeric_exact':0,'relations_exact':0,'invalid':0}
    for w,a,l,t,_ in cases:
        p=prediction(model,w,a,l)
        ne=p.stocks==t.stocks
        re=all(getattr(p,k)==getattr(t,k) for k in PREDICATES)
        d['exact']+=int(ne and re);d['numeric_exact']+=int(ne);d['relations_exact']+=int(re)
        d['invalid']+=int(any(v<0 or v>c for v,c in zip(p.stocks,p.capacities)))
    return d


def rollout(model,prediction,seed,length=45):
    rng=np.random.default_rng(seed)
    w,_,_=sample(rng,9,9,1,5)
    gold=w; state=w; n_exact=0; first=None;halt=None;changed=0
    for j in range(length):
        want=(j%4!=0)
        for _ in range(160):
            ids=[int(q) for q in rng.choice(len(w.stocks),3,replace=False)]
            a=NumericAction(*ids,int(rng.integers(1,6)),str(rng.choice(OPS)))
            law=JointLaw(NumericLaw(bool(rng.random()<.25),False,False),
                         str(rng.choice(REL_MODES[1:])))
            target,_=reference_next(gold,a,law)
            if (not exact_world(gold,target))==want:break
        changed+=int(not exact_world(gold,target))
        try: result=prediction(model,state,a,law)
        except ValueError:
            halt=j+1;break
        state=result;gold=target
        good=exact_world(state,gold)
        n_exact+=int(good)
        if not good and first is None:first=j+1
        if any(v<0 or v>c for v,c in zip(state.stocks,state.capacities)):
            halt=j+1;break
    return {'seed':seed,'length':length,'steps_run':j+1,'exact_steps':n_exact,
            'full':halt is None and first is None and j+1==length,
            'first_error':first,'invalid_halt':halt,'changed_actions':changed}


def audit(paths,out='results_v67/heldout_audit.json',n45=12,n90=8):
    torch.set_num_threads(1);start=time.perf_counter()
    cases={'ordinary':make_cases(2670001,160,5,12),
           'larger':make_cases(2670201,75,14,22),
           'amount_6':make_cases(2670401,75,5,12,6,6),
           'boundary':boundary_cases(2670601,100)[0],
           'four_mode':contrastive_cases(2670801,40,5,12)}
    candidates=[('v65_seed654',load_base('checkpoints_v65/joint_mixed_seed654.pt'),predict_base),
                ('v65_seed655',load_base('checkpoints_v65/joint_mixed_seed655.pt'),predict_base)]
    candidates += [(Path(p).stem,load(p),predict) for p in paths]
    results={}
    for name,model,fn in candidates:
        suites={k:score(model,v,fn) for k,v in cases.items()}
        rolls45=[rollout(model,fn,2671001+i,45) for i in range(n45)]
        rolls90=[rollout(model,fn,2672001+i,90) for i in range(n90)]
        results[name]={'datasets':suites,'rollouts45':rolls45,'rollouts90':rolls90,
          'full45':sum(x['full'] for x in rolls45),
          'full90':sum(x['full'] for x in rolls90),
          'exact45':sum(x['exact_steps'] for x in rolls45),
          'exact90':sum(x['exact_steps'] for x in rolls90),
          'invalid45':sum(x['invalid_halt'] is not None for x in rolls45),
          'invalid90':sum(x['invalid_halt'] is not None for x in rolls90)}
        print(name,{k:v['exact'] for k,v in suites.items()},
              '45',results[name]['full45'],results[name]['exact45'],
              '90',results[name]['full90'],results[name]['exact90'],flush=True)
    d={'schema':'v67_honest_audit_v1','reserved_seeds':[2670001,2670201,2670401,2670601,2670801,2671001,2672001],
       'teacher_only_in_evaluation':True,'identical_cases_all_models':True,
       'no_runtime_stock_repair':True,'elapsed_seconds':round(time.perf_counter()-start,2),
       'models':results}
    Path(out).parent.mkdir(parents=True,exist_ok=True)
    Path(out).write_text(json.dumps(d,indent=2,ensure_ascii=False))
    return d

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+');p.add_argument('--n45',type=int,default=12);p.add_argument('--n90',type=int,default=8);p.add_argument('--out',default='results_v67/heldout_audit.json')
    a=p.parse_args();audit(a.paths,a.out,a.n45,a.n90)
