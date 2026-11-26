"""Completely reserved held-out evaluation of matched sequence BPTT/control arms."""
from pathlib import Path
import json,time
import torch
from twm_v63.train import make_cases
from twm_v63.evaluate import load, score, rollout, permutations, exact_world
from twm_v63.inference import predict
from twm_v65.scenarios import contrastive_cases
from twm_v65.fresh_audit import counterfactual_four
from .train import make_episodes,dev_score

MODELS={
  'parent_654':'checkpoints_v65/joint_mixed_seed654.pt',
  'control_691':'checkpoints_v69/teacher_forced_seed691.pt',
  'bptt_691':'checkpoints_v69/bptt_seed691.pt',
  'parent_655':'checkpoints_v65/joint_mixed_seed655.pt',
  'control_692':'checkpoints_v69/teacher_forced_seed692.pt',
  'bptt_692':'checkpoints_v69/bptt_seed692.pt',
}

def audit(rolling=8,long=5,output='results_v69/heldout_audit.json'):
    t=time.time();torch.set_num_threads(1)
    one=make_cases(3100001,150,5,12)
    large=make_cases(3110001,75,14,22)
    unseen=make_cases(3120001,75,5,12,6,6)
    cfs=contrastive_cases(3130001,30,5,12)
    sequences=make_episodes(3140001,30,horizon=5)
    results={}
    for label,path in MODELS.items():
        m=load(path)
        r={
          'ordinary':score(m,one),
          'larger':score(m,large),
          'unseen_amount6':score(m,unseen),
          'counterfactual_four':counterfactual_four(m,cfs),
          'short_5step_episodes':dev_score(m,sequences),
        }
        for length,n,first in ((45,rolling,3150001),(90,long,3160001)):
            trajectories=[rollout(m,seed=first+i,length=length) for i in range(n)]
            r[f'rollout_{length}']={
                'full_episodes':sum(x['steps_run']==length and x['exact_steps']==length for x in trajectories),
                'count':n,'exact_states':sum(x['exact_steps'] for x in trajectories),
                'invalid_count':sum(x['halted_at_step'] is not None for x in trajectories),
                'trajectories':trajectories}
        results[label]=r
        print(label,'ordinary',r['ordinary']['full_exact'],'/150',
              'amount6',r['unseen_amount6']['full_exact'],'/75',
              'cf',r['counterfactual_four']['variants_exact'],'/120',
              '45',r['rollout_45']['full_episodes'],'/',rolling,
              '90',r['rollout_90']['full_episodes'],'/',long,flush=True)
    doc={'description':'Independent same-case audit; checkpoints selected on separate validation episodes.',
         'one_step_seeds':[3100001,3110001,3120001,3130001],
         'five_step_seed':3140001,'rollout_45_seed':3150001,'rollout_90_seed':3160001,
         'eventually_perfect_full_state_requires_all_numeric_and_relation_facts':True,
         'runtime_oracle_access':False,'no_runtime_repairs':True,'model_paths':MODELS,
         'results':results,'elapsed_sec':round(time.time()-t,2)}
    Path(output).parent.mkdir(parents=True,exist_ok=True)
    Path(output).write_text(json.dumps(doc,indent=2,ensure_ascii=False))
    return doc

if __name__=='__main__':audit()
