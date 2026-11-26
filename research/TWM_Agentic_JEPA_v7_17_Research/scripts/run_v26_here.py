"""Run TWM v2.6 on local CPU without Colab, default: illustrative trajectory."""
from __future__ import annotations
import argparse,random,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from twm_v26.data import make_episode
from twm_v26.rollout import AutonomousRollout
from twm_v26.sparse import load


def demo(seed=26502,length=6):
    rng=random.Random(seed)
    task=make_episode(rng,length=length,switched=True,
                      hop_range=(2,6),link_arity=3,distractors=2)
    model=load()
    trace=AutonomousRollout(model).run(task.initial,task.requests)
    print('TWM v2.6 — autonomous trajectory; true states NEVER passed into model')
    print('initial facts:',len(task.initial.facts),'entities:',len(task.initial.entities))
    previous=task.initial
    for pred,truth in zip(trace.steps,task.truths):
        plus=pred.state.facts-previous.facts
        minus=previous.facts-pred.state.facts
        print(f'#{pred.index+1} {pred.tag:20s} status={pred.status:18s} '
              f'valid={pred.valid} | add={len(plus)} remove={len(minus)} '
              f'| exact_state={pred.state.facts==truth.facts} '
              f'| neural_reasoning={pred.reasoning_steps}')
        previous=pred.state
    print('FINAL:',trace.status,'exact:',trace.final.facts==task.truths[-1].facts)


def main():
    pa=argparse.ArgumentParser();pa.add_argument('--test',action='store_true')
    pa.add_argument('--benchmark',action='store_true')
    pa.add_argument('--ablations',action='store_true')
    pa.add_argument('--n',type=int,default=6)
    pa.add_argument('--seed',type=int,default=26502)
    pa.add_argument('--length',type=int,default=6)
    args=pa.parse_args()
    if args.test:
        sys.exit(subprocess.call([sys.executable,'-m','pytest','-q','tests'],cwd=ROOT))
    if args.benchmark:
        from twm_v26.benchmark import evaluate
        evaluate(n=args.n,seed=args.seed,
                 out=f'results_v26/benchmark_local_{args.seed}.json');return
    if args.ablations:
        from twm_v26.ablations import evaluate
        evaluate(n=args.n,seed=args.seed,
                 output=f'results_v26/ablations_local_{args.seed}.json');return
    demo(seed=args.seed,length=args.length)

if __name__=='__main__':main()
