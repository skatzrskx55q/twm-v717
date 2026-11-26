"""Heldout 90-step local transition error detection; teacher only offline."""
from pathlib import Path
import json,argparse
import numpy as np
import torch
from twm_v61.scenarios import sample
from twm_v61.world import validate
from twm_v63.evaluate import load,exact_world
from twm_v63.teacher import reference_next
from twm_v63.inference import predict
from twm_v64.onpolicy import action_and_law
from .confidence import load_risk
from .confidence_fit import roc_auc


def audit(model_path,risk_path,seed=1930101,episodes=24,length=90,out='results_v66/trajectory_risk.json'):
    torch.set_num_threads(1)
    model=load(model_path);risk=load_risk(risk_path)
    rng=np.random.default_rng(seed);records=[];ep_stats=[]
    for i in range(episodes):
        state,_,_=sample(rng,8,11,1,5)
        incorrect=0;invalid=0;global_first=None
        # Gold trail is NEVER fed to predictor; oracle is only the scoring teacher.
        oracle=state
        for step in range(length):
            a,l=action_and_law(rng,len(state.stocks))
            # Test planner may choose an informative action from the gold state.
            for attempt in range(20):
                ac,la=action_and_law(rng,len(state.stocks))
                t,_=reference_next(oracle,ac,la)
                if (t!=oracle)==(step%4!=0):a,l=ac,la;break
            local_gold,_=reference_next(state,a,l)
            oracle,_=reference_next(oracle,a,l)
            score=risk.risk(model,state,a,l)
            future=predict(model,state,a,l)
            bad=int(not exact_world(future,local_gold))
            incorrect+=bad
            if global_first is None and not exact_world(future,oracle):global_first=step+1
            records.append({'episode':i,'step':step+1,'local_error':bad,'score':score,
                            'global_exact':exact_world(future,oracle)})
            try:validate(future,a,l.numeric)
            except ValueError:
                invalid=1;break
            state=future
        ep_stats.append({'episode':i,'steps':step+1,'local_errors':incorrect,'invalid':invalid,
                         'global_first_wrong':global_first})
    y=np.array([r['local_error'] for r in records]);p=np.array([r['score'] for r in records]);
    idx=np.argsort(p)[:int(len(p)*.8)]
    result={'seed':seed,'episodes':episodes,'requested_steps':length,
            'observed_steps':len(y),'local_errors':int(y.sum()),'error_rate':float(y.mean()),
            'local_error_auc':roc_auc(y,p),'coverage80_error_rate':float(y[idx].mean()),
            'coverage80_errors':int(y[idx].sum()),'invalid_episodes':sum(e['invalid'] for e in ep_stats),
            'full_global_episodes':sum(e['steps']==length and e['global_first_wrong'] is None for e in ep_stats),
            'oracle_used_only_as_offline_evaluator':True,
            'no_oracle_state_injection':True,'episodes_details':ep_stats}
    Path(out).parent.mkdir(parents=True,exist_ok=True)
    Path(out).write_text(json.dumps(result,indent=2,ensure_ascii=False))
    print('trajectory',model_path,'errors',result['local_errors'],'/',len(y),
        'auc',result['local_error_auc'],'risk80',result['coverage80_error_rate'],
        'invalid',result['invalid_episodes'],flush=True)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',default='checkpoints_v65/joint_mixed_seed654.pt');
    p.add_argument('--risk',default='checkpoints_v66/risk_seed666.pt');p.add_argument('--out',default='results_v66/trajectory_risk.json')
    a=p.parse_args();audit(a.model,a.risk,out=a.out)
