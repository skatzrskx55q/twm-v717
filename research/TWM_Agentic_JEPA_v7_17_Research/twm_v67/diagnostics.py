"""Research-only first-divergence analysis. Teacher is never used by inference."""
import json
from pathlib import Path
import numpy as np
import torch
from twm_v61.scenarios import sample
from twm_v61.world import NumericAction,NumericLaw,OPS
from twm_v63.world import JointLaw,REL_MODES,PREDICATES
from twm_v63.teacher import reference_next
from twm_v63.evaluate import load as load_base,exact_world
from twm_v63.inference import predict as base_predict
from .evaluate import load
from .inference import predict

def first_errors(model,fn,seeds,length=45):
    counts={'episodes':len(seeds),'no_first_error':0,'numeric_only':0,
            'relation_only':0,'numeric_and_relation':0,
            'event_mismatch':0,'first_error_accepted_gold':0,
            'first_error_rejected_gold':0,'early_first_error_le_10':0,
            'first_error_steps':[]}
    for seed in seeds:
        rng=np.random.default_rng(seed)
        w,_,_=sample(rng,9,9,1,5)
        gold=w;forecast=w;found=False
        for k in range(length):
            want=(k%4!=0)
            for _ in range(160):
                roles=[int(q) for q in rng.choice(len(w.stocks),3,replace=False)]
                a=NumericAction(*roles,int(rng.integers(1,6)),str(rng.choice(OPS)))
                law=JointLaw(NumericLaw(bool(rng.random()<.25),False,False),
                             str(rng.choice(REL_MODES[1:])))
                gt,event=reference_next(gold,a,law)
                if (not exact_world(gold,gt))==want:break
            try:
                p,details=fn(model,forecast,a,law,return_details=True)
            except ValueError:
                counts['first_error_steps'].append(k+1)
                found=True;break
            if not exact_world(p,gt):
                numeric=p.stocks!=gt.stocks
                relations=any(getattr(p,r)!=getattr(gt,r) for r in PREDICATES)
                if numeric and relations:counts['numeric_and_relation']+=1
                elif numeric:counts['numeric_only']+=1
                elif relations:counts['relation_only']+=1
                counts['event_mismatch']+=int(int(event)!=details['accepted'])
                counts['first_error_accepted_gold']+=int(bool(event))
                counts['first_error_rejected_gold']+=int(not event)
                counts['first_error_steps'].append(k+1)
                counts['early_first_error_le_10']+=int(k<10)
                found=True;break
            gold=gt;forecast=p
        if not found:counts['no_first_error']+=1
    return counts

def main():
    torch.set_num_threads(1)
    seeds=list(range(2673001,2673031))
    candidates=[('v65_seed654',load_base('checkpoints_v65/joint_mixed_seed654.pt'),base_predict),
                ('v65_seed655',load_base('checkpoints_v65/joint_mixed_seed655.pt'),base_predict),
                ('coupled_seed671',load('checkpoints_v67/coupled_seed671.pt'),predict),
                ('coupled_seed672',load('checkpoints_v67/coupled_seed672.pt'),predict)]
    result={'seed_first':seeds[0],'seed_last':seeds[-1],
      'explanation':'First divergence from gold is classified; teacher strictly evaluation-only.',
      'models':{}}
    for name,model,fn in candidates:
        counts=first_errors(model,fn,seeds)
        result['models'][name]=counts
        print(name,{k:v for k,v in counts.items() if k!='first_error_steps'},flush=True)
    Path('results_v67/first_error_diagnostics.json').write_text(json.dumps(result,indent=2))
    return result

if __name__=='__main__':main()
