"""Frozen heldout risk coverage study, disjoint from training/development seeds."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from twm_v63.evaluate import load
from .confidence import load_risk
from .confidence_fit import gather,evaluate,roc_auc

SEEDS={'holdout':1926600,'transfer':1926700}

def audit(model_path,risk_path,other=None,out='results_v66/risk_audit.json'):
    torch.set_num_threads(1)
    head=load_risk(risk_path)
    output={'heldout_seed':SEEDS['holdout'],'train_and_dev_seeds':'< 1,400,000',
            'risk_path':risk_path,'trained_for_model':model_path,
            'semantics':'uncertainty reporting only; no state repair or threshold-based semantic changes',
            'models':{}}
    for idx,p in enumerate([model_path]+([other] if other else [])):
        m=load(p);data=gather(m,SEEDS['holdout']+idx*100,ordinary=500,boundary=300,visited=300)
        scores=evaluate(head,m,data)
        for name,z in data.items():
            # Neural event margin alone as a trivial baseline ranking.
            Y=z['y']; raw=z['x'][:,1]
            scores[name]['event_uncertainty_auc']=roc_auc(Y,raw)
        output['models'][Path(p).stem]=scores
        print(Path(p).stem,{k:(v['errors'],v['count'],round(v['roc_auc'],3) if v['roc_auc'] else None,
            round(v['risk_covered80'],4)) for k,v in scores.items()},flush=True)
    Path(out).parent.mkdir(exist_ok=True,parents=True)
    Path(out).write_text(json.dumps(output,indent=2,ensure_ascii=False))
    return output

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',default='checkpoints_v65/joint_mixed_seed654.pt')
    p.add_argument('--risk',default='checkpoints_v66/risk_seed666.pt')
    p.add_argument('--other',default='checkpoints_v65/joint_mixed_seed655.pt')
    p.add_argument('--out',default='results_v66/risk_audit.json')
    a=p.parse_args();audit(a.model,a.risk,a.other,a.out)
