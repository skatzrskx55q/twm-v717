"""Second, fully held-out audit reserved until after curriculum tuning."""
import json
from pathlib import Path
from .evaluate import load,score,counterfactual,permutations,rollout
from .train import make_cases


def run(paths,out='results_v63/fresh_audit.json'):
    suites={
      'new_ordinary':make_cases(680001,120,4,10,1,5),
      'new_large':make_cases(680201,60,15,23,1,5),
      'new_amount_6':make_cases(680401,60,7,12,6,6),
      'new_mixed':make_cases(680601,120,8,14,1,5)}
    runs={}
    for path in paths:
        m=load(path)
        r={'suites':{name:score(m,v) for name,v in suites.items()},
           'long_rollouts':[rollout(m,s,45) for s in (690001,690002,690003)]}
        runs[Path(path).stem]=r
        print(Path(path).stem,{k:(v['full_exact'],v['total'],v['positive_relation_full_exact']) for k,v in r['suites'].items()},
              [(v['exact_steps'],v['first_incorrect_step']) for v in r['long_rollouts']],flush=True)
    data={'seed_interval':'680001-690003: unused by train, dev, first audit',
          'models':runs,'full_state_exact':'numeric AND all own/link/near relation sets'}
    Path(out).write_text(json.dumps(data,indent=2,ensure_ascii=False))
    return data

if __name__=='__main__':
    run(['checkpoints_v63/joint_seed91.pt','checkpoints_v63/joint_seed92.pt','checkpoints_v63/joint_rollout_seed92.pt'])
