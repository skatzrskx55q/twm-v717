"""Run TWM v2.2 wholly on local CPU, no Colab or network access needed.

By default: reuse the shipped trained checkpoints and evaluate them on fresh
synthetic examples, without overwriting checkpoints. Pass --train to fine-tune.
"""
import argparse
import json
import sys
from pathlib import Path

# Allow direct execution: `python scripts/run_v22_here.py` from project root.
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from twm_v2.train import load as load_v2
from twm_v22.benchmark import compare
from twm_v22.heldout import score
from twm_v22.train import train


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--train',action='store_true')
    ap.add_argument('--steps',type=int,default=450)
    ap.add_argument('--samples',type=int,default=100)
    ap.add_argument('--seed',type=int,default=330117)
    ap.add_argument('--out',default='results_v22/latest_run.json')
    a=ap.parse_args()
    torch.set_num_threads(min(2,torch.get_num_threads()))
    pretrained='checkpoints/twm_v2.pt'
    improved='checkpoints/twm_v2_hardneg_only.pt'
    if a.train:
        # Identical architecture, changed training curriculum. Do not overwrite
        # either checkpoint included in the release.
        improved='checkpoints/twm_v22_user_retrained.pt'
        train(steps=a.steps,seed=64002,base=pretrained,save=improved,
              log_every=max(1,a.steps//6),ablate_calibration=True)
    old=load_v2(pretrained)
    new=load_v2(improved)
    comparison=compare(old,new,n=a.samples,seed=a.seed)
    multi={'v2_1':score(old,n=a.samples,seed=a.seed+17),
           'v2_2':score(new,n=a.samples,seed=a.seed+17)}
    obj={'comparison':comparison,'multi_effect':multi,
         'training_invoked':a.train,'note':'For model v2.2, the primary change is data curriculum.'}
    dest=Path(a.out);dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'Wrote: {dest}')
    for name in ('v2_1','v2_2'):
        print(name,'correct near-miss pairs:',
              [round(x['both_validity_accuracy'],3)
               for x in comparison[name]['near_misses']])
    return obj

if __name__=='__main__':main()
