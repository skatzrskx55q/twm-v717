"""Deterministic independent v5.6 audit. Training not invoked."""
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pathlib import Path
import torch
from twm_v56.model import FinalFactModel
from twm_v56.train import assess,paired_assess
from twm_v56.scenarios import collision_world
from twm_v55.holdout import novel_effect_world
from twm_v55.scenarios import training_world
from twm_v56.pair_eval import evaluate_pair,ablate_relation_evidence
from twm_v56.pair_scenarios import cyclic_story,key_door_world
from twm_v56.pair_inference import mixed_rollout,predict_pair
from twm_v56.pair_teacher import reference_next_pair
from twm_v54.teacher import reference_next
from twm_v56.pair_world import PairRule


def evaluate_seed(seed):
    m=FinalFactModel()
    m.load_state_dict(torch.load(f'checkpoints/v56_seed{seed}.pt',weights_only=True,
                                 map_location='cpu')['state_dict'])
    m.eval()
    w,actions=cyclic_story(cycles=8)
    predictions=mixed_rollout(m,w,actions)
    exact=changed=0
    for action,got in zip(actions,predictions):
        nxt=reference_next_pair(w,action) if isinstance(w.rules[action.name],PairRule) else reference_next(w,action)
        changed+=nxt.facts!=w.facts
        exact+=got.facts==nxt.facts
        w=nxt
    scaled_exact=scaled_changed=0
    for case in range(92_000_000,92_000_020):
        ww,aa=key_door_world(case,keys=5,doors=5)
        gold=reference_next_pair(ww,aa)
        pred,_=predict_pair(m,ww,aa)
        scaled_exact+=pred.facts==gold.facts
        scaled_changed+=gold.facts!=ww.facts
    return {
      'conflicts':assess(m,collision_world,start=90_000_000,count=20),
      'old_samepred':assess(m,lambda s:novel_effect_world(s,kind='samepred'),
                            start=31_000_000,count=30),
      'unseen_samepred':assess(m,lambda s:novel_effect_world(s,kind='samepred'),
                               start=91_000_000,count=20),
      'single_baseline':assess(m,training_world,start=94_000_000,count=20),
      'single_flip':paired_assess(m,start=96_000_000,count=20),
      'pairs':evaluate_pair(m,start=90_000_000,count=20),
      'pair_ablation':ablate_relation_evidence(m,start=97_000_000,count=20),
      'cyclic_rollout':{'correct':exact,'total':len(actions),'true_changes':changed},
      'eleven_entities':{'exact':scaled_exact,'total':20,'true_changes':scaled_changed}
    }


def main():
    torch.set_num_threads(1)
    results={'version':'v5.6','data_splits':'Quick audit 90M-97M; training seeds 0-1M; see earlier larger split results',
             'models':{str(s):evaluate_seed(s) for s in (60,61,62)}}
    path=Path('results_v56/heldout_uniform.json')
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n')
    for key,item in results['models'].items():
        print(key, 'collisions', item['conflicts']['exact'],'/',item['conflicts']['total'],
              'samepred',item['unseen_samepred']['exact'],'/',item['unseen_samepred']['total'],
              'paired',item['pairs']['law_swap'], 'rollout',item['cyclic_rollout'])

if __name__=='__main__':main()
