"""Strict held-out scoring; explicit old vs new comparison on identical worlds.

The reference oracle is used only inside this evaluation module.
"""
import argparse,json
from pathlib import Path
from twm_v63.evaluate import load,score,rollout,exact_world
from twm_v63.train import make_cases
from twm_v63.teacher import reference_next
from twm_v63.inference import predict
from twm_v61.scenarios import sample
from twm_v61.world import permute
from .onpolicy import collect
import numpy as np
import torch


def run(paths,output='results_v64/audit.json',rollout_count=10,length=45):
    torch.set_num_threads(1)
    datasets={
      'ordinary':make_cases(770001,140,4,10,1,5),
      'large':make_cases(770201,80,15,22,1,5),
      'unseen_amount_6':make_cases(770401,80,7,12,6,6),
      'mixed':make_cases(770601,140,8,14,1,5),
    }
    results={}
    for path in paths:
        model=load(path)
        suites={name:score(model,cases) for name,cases in datasets.items()}
        rolls=[rollout(model,seed=790001+i,length=length) for i in range(rollout_count)]
        r={'suites':suites,'rollouts':rolls,
           'rollouts_full_exact':sum(int(x['steps_run']==length and x['exact_steps']==length) for x in rolls),
           'total_exact_rollout_steps':sum(x['exact_steps'] for x in rolls),
           'first_error_mean_excluding_none':float(np.mean([x['first_incorrect_step'] for x in rolls if x['first_incorrect_step'] is not None])) if any(x['first_incorrect_step'] is not None for x in rolls) else None,
           'invalid_rollouts':sum(x['halted_at_step'] is not None for x in rolls)}
        results[Path(path).stem]=r
        print('AUDIT',Path(path).stem,{name:f"{d['full_exact']}/{d['total']}" for name,d in suites.items()},
              'rollout',r['rollouts_full_exact'],'/',rollout_count,
              'exact steps',r['total_exact_rollout_steps'],
              'invalid',r['invalid_rollouts'],flush=True)
    output_data={'seed_intervals':{'test':[770001,770201,770401,770601],
                                  'rollouts':[790001,790001+rollout_count-1]},
            'all_worlds_held_out':True,'full_state_exact':'stocks AND owns/links/nearby',
            'no_repair_of_invalid_model_states':True,'rollout_length':length,
            'rollout_count':rollout_count,'models':results}
    Path(output).parent.mkdir(parents=True,exist_ok=True)
    Path(output).write_text(json.dumps(output_data,indent=2,ensure_ascii=False))
    return output_data

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('checkpoints',nargs='+');a.add_argument('--out',default='results_v64/audit.json')
    a.add_argument('--rollouts',type=int,default=10)
    x=a.parse_args();run(x.checkpoints,x.out,x.rollouts)
