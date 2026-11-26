"""TWM v3.0 CPU-only, no Colab necessary."""
import argparse,json,subprocess,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
ap=argparse.ArgumentParser()
ap.add_argument('--test',action='store_true')
ap.add_argument('--train',action='store_true')
ap.add_argument('--benchmark',action='store_true')
ap.add_argument('--groups',type=int,default=75)
ap.add_argument('--seed',type=int,default=330501)
a=ap.parse_args()
if a.test:
    raise SystemExit(subprocess.call([sys.executable,'-m','pytest','-q','tests'],cwd=root))
if a.train:
    from twm_v30.train import train
    r=train();print(json.dumps({k:v for k,v in r.items() if k!='history'},indent=2));raise SystemExit()
if a.benchmark:
    from twm_v30.benchmark import benchmark
    r=benchmark(seed=a.seed,groups_per_family=a.groups)
    print(json.dumps({k:r[k] for k in ('exact_cases','cases','both_correct_pairs','pairs','seconds')},indent=2));raise SystemExit()
from twm_v30.data import make_dataset
from twm_v30.model import load,predict
p,q=make_dataset(seed=a.seed,groups=1,split='eval',kind='condition_swap',condition_count=4)
m=load(str(root/'checkpoints/twm_v30_rules.pt'))
for trial in (p,q):
    result=predict(m,trial.world,trial.action)
    print(json.dumps(dict(rule_variant=trial.variant,valid=result.valid,
                          correct=result.valid==trial.valid and result.state.facts==trial.truth.facts,
                          fact_changes=len(trial.world.facts.symmetric_difference(result.state.facts))),ensure_ascii=False))
