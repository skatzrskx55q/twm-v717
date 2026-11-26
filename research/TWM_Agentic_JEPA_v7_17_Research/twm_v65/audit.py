"""v6.5 independent audit; oracle only in held-out evaluation.

Every checkpoint sees the same worlds. The test-seed interval is disjoint from
training and development (9xx000 seeds used only in this module).
"""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from twm_v63.train import make_cases
from twm_v63.evaluate import load,score,rollout,exact_world
from twm_v63.inference import predict
from twm_v63.world import PREDICATES
from .scenarios import contrastive_cases
from .train import relation_score


def counterfactual_four(model,cases):
    assert len(cases)%4==0
    variants_exact=0; all_exact=0; mode_rows={}
    for j in range(0,len(cases),4):
        correct=[]
        for w,a,l,t,e in cases[j:j+4]:
            p=predict(model,w,a,l)
            good=exact_world(p,t);correct.append(good)
            row=mode_rows.setdefault(l.relation_mode,{'exact':0,'total':0})
            row['exact']+=int(good);row['total']+=1
        all_exact+=int(all(correct));variants_exact+=sum(correct)
    return {'full_exact_four_mode_worlds':all_exact,
            'base_worlds':len(cases)//4,'variants_exact':variants_exact,
            'total_variants':len(cases),'modes':mode_rows}


def audit(paths,rollouts=12,length=45,out='results_v65/heldout_audit.json'):
    start=time.time();torch.set_num_threads(1)
    suites={
      'ordinary':make_cases(970001,250,5,12,1,5),
      'larger':make_cases(970301,120,16,26,1,5),
      'unseen_amount_6':make_cases(970501,120,5,12,6,6),
    }
    contrast=contrastive_cases(970701,110,5,13)
    data={'audit_seeds':{'ordinary':970001,'larger':970301,'unseen_amount_6':970501,
                         'four_mode_worlds':970701,'rollouts_first':980001},
          'no_teacher_in_runtime':True,'no_invalid_state_repair':True,
          'all_checkpoints_same_cases':True,'rollout_length':length,'rollout_count':rollouts,
          'models':{}}
    for path in paths:
        m=load(path)
        cases={name:score(m,cs) for name,cs in suites.items()}
        c=counterfactual_four(m,contrast)
        rel=relation_score(m,contrast)
        rs=[rollout(m,seed=980001+i,length=length) for i in range(rollouts)]
        name=Path(path).stem
        entry={'datasets':cases,'four_mode':c,'contrastive_relation_errors':rel['relation_fact_errors'],
               'rollouts':rs,
               'autonomous_full':sum(r['steps_run']==length and r['exact_steps']==length for r in rs),
               'autonomous_exact_steps':sum(r['exact_steps'] for r in rs),
               'autonomous_invalid':sum(r['halted_at_step'] is not None for r in rs),
               'mean_first_error':float(np.mean([r['first_incorrect_step'] for r in rs if r['first_incorrect_step'] is not None])) if any(r['first_incorrect_step'] is not None for r in rs) else None}
        data['models'][name]=entry
        print(name, 'ordinary',cases['ordinary']['full_exact'],'/250',
              'larger',cases['larger']['full_exact'],'/120',
              'amount6',cases['unseen_amount_6']['full_exact'],'/120',
              'four_mode',c['variants_exact'],'/440','allfour',c['full_exact_four_mode_worlds'],'/110',
              'roll',entry['autonomous_full'],'/',rollouts,
              'exact steps',entry['autonomous_exact_steps'],'invalid',entry['autonomous_invalid'],flush=True)
    data['elapsed_s']=round(time.time()-start,2)
    Path(out).parent.mkdir(parents=True,exist_ok=True)
    Path(out).write_text(json.dumps(data,indent=2,ensure_ascii=False))
    return data

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+')
    p.add_argument('--rollouts',type=int,default=12)
    p.add_argument('--out',default='results_v65/heldout_audit.json')
    x=p.parse_args();audit(x.paths,x.rollouts,out=x.out)
