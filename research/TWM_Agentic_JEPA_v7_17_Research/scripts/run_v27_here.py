"""TWM v2.7 local CPU development entry point; Colab not required."""
from __future__ import annotations
import argparse,json,random,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    pa=argparse.ArgumentParser()
    mode=pa.add_mutually_exclusive_group()
    mode.add_argument('--train',action='store_true')
    mode.add_argument('--test',action='store_true')
    mode.add_argument('--benchmark',action='store_true')
    mode.add_argument('--chain',action='store_true')
    pa.add_argument('--steps',type=int,default=3500)
    pa.add_argument('--n',type=int,default=150)
    pa.add_argument('--seed',type=int,default=27011)
    args=pa.parse_args()
    if args.test:
        sys.exit(subprocess.call([sys.executable,'-m','pytest','-q','tests'],cwd=ROOT))
    if args.train:
        from twm_v27.train import train
        train(steps=args.steps,seed=args.seed)
        return
    if args.benchmark:
        from twm_v27.benchmark import evaluate
        res=evaluate(n=args.n,seed=args.seed,
                     output=f'results_v27/eval_{args.seed}.json')
        print(json.dumps(res['scenarios'],ensure_ascii=False,indent=2));return
    if args.chain:
        from twm_v27.chain_benchmark import evaluate
        res=evaluate(n=args.n,seed=args.seed,
                     output=f'results_v27/chains_{args.seed}.json')
        print(json.dumps(res['outcomes'],ensure_ascii=False,indent=2));return
    from twm_v27.data import make_trial
    from twm_v27.model import load,V27Transition
    from twm_v26.sparse import load as load_validity
    t=make_trial(random.Random(args.seed),split='v27_demo',acted=5,controls=5,
                 noises=8,paired=True,difficulty='shifted')
    engine=V27Transition(load('checkpoints/twm_v27_multiobs.pt'),load_validity())
    next_world,valid,audit=engine.predict_audited(t.observations,t.target,t.target_action)
    print('TWM v2.7 CPU demo: TRAINING/TRUTH only used for evaluation after inference')
    print('valid:',valid,'status:',audit['status'],'selected:',audit.get('applied'))
    print('exact_state:',next_world.facts==t.truth.facts)
    print('proposed novel predicates:',len({a.pred for a in next_world.facts-t.target.facts}))

if __name__=='__main__':main()
