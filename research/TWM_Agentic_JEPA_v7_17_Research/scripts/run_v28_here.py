"""v2.8 local CPU entrypoint. No Colab required."""
import argparse,subprocess,sys,json,random
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--test',action='store_true');p.add_argument('--train',action='store_true')
    p.add_argument('--benchmark',action='store_true');p.add_argument('--n',type=int,default=35)
    p.add_argument('--seed',type=int,default=28311)
    p.add_argument('--difficulty',default='paired')
    a=p.parse_args()
    if a.test:
        raise SystemExit(subprocess.call([sys.executable,'-m','pytest','-q','tests'],cwd=ROOT))
    if a.train:
        from twm_v28.train import train
        print(train());return
    if a.benchmark:
        from twm_v28.benchmark import benchmark
        print(json.dumps(benchmark(a.n,a.seed,difficulty=a.difficulty),indent=2));return
    from twm_v28.data import make_remote_trial
    from twm_v28.model import load
    trial=make_remote_trial(random.Random(a.seed),split='demo28',hops=8)
    model=load(validity=True,selector_variant='v28')
    predicted,valid,diag=model.predict_audited(trial.observations,trial.target,trial.target_action)
    print('v2.8 CPU demo; generator truth consulted ONLY after prediction')
    print('valid=',valid,'status=',diag['status'], 'applied=',diag['applied'])
    print('full_state_exact=',predicted.facts==trial.truth.facts)

if __name__=='__main__':main()
