"""Fresh heldout side-by-side audits. The reference oracle is evaluation-only."""
import json,time
from pathlib import Path
import torch
from twm_v63.evaluate import load as load_base,exact_world
from twm_v63.train import make_cases
from twm_v67.evaluate import rollout,score
from twm_v65.scenarios import contrastive_cases
from twm_v66.train import boundary_cases
from twm_v63.inference import predict as base_predict
from .model import LocalFactTransition
from .inference import predict

def load(path):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    base=load_base(ck['parent'])
    m=LocalFactTransition(base,ck['hidden'])
    m.load_state_dict(ck['state_dict'])
    m.eval()
    return m

def audit(checkpoints,seed=2680001,n45=16,n90=10,out='results_v68/fresh_audit.json'):
    torch.set_num_threads(1);start=time.perf_counter()
    suites={
        'ordinary':make_cases(seed,120,5,12),
        'larger':make_cases(seed+10000,70,14,24),
        'amount_6':make_cases(seed+20000,70,5,12,6,6),
        'boundary':boundary_cases(seed+30000,90)[0],
        'counterfactual_four_modes':contrastive_cases(seed+40000,35,5,12),
    }
    models=[('v65_654',load_base('checkpoints_v65/joint_mixed_seed654.pt'),base_predict),
            ('v65_655',load_base('checkpoints_v65/joint_mixed_seed655.pt'),base_predict)]
    models += [(Path(p).stem,load(p),predict) for p in checkpoints]
    result={'reserved_heldout_seed':seed,'same_cases_for_all_models':True,'teacher_used_only_in_evaluation':True,
            'models':{}}
    for label,m,fn in models:
        val={k:score(m,vs,fn) for k,vs in suites.items()}
        r45=[rollout(m,fn,seed+50000+i,45) for i in range(n45)]
        r90=[rollout(m,fn,seed+60000+i,90) for i in range(n90)]
        rr={'datasets':val,'rollouts45':r45,'rollouts90':r90,
            'full45':sum(x['full'] for x in r45),'full90':sum(x['full'] for x in r90),
            'exact45':sum(x['exact_steps'] for x in r45),'exact90':sum(x['exact_steps'] for x in r90),
            'invalid45':sum(x['invalid_halt'] is not None for x in r45),
            'invalid90':sum(x['invalid_halt'] is not None for x in r90)}
        result['models'][label]=rr
        print('AUDIT',label,[(k,v['exact'],v['total']) for k,v in val.items()],
              '45',rr['full45'],rr['exact45'],'90',rr['full90'],rr['exact90'],flush=True)
        Path(out).parent.mkdir(parents=True,exist_ok=True)
        result['seconds_so_far']=round(time.perf_counter()-start,2)
        Path(out).write_text(json.dumps(result,ensure_ascii=False,indent=2))
    return result
