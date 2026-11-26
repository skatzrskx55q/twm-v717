"""TWM v2.4: reproducible local/offline entry point, no Colab required.

Usage:
  python scripts/run_v24_here.py --test
  python scripts/run_v24_here.py --benchmark --n 80 --seed 100240
  python scripts/run_v24_here.py --train --steps 900 --save checkpoints/new_v24.pt
"""
import argparse,os,subprocess,sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser()
    options=p.add_mutually_exclusive_group(required=True)
    options.add_argument('--test',action='store_true')
    options.add_argument('--benchmark',action='store_true')
    options.add_argument('--train',action='store_true')
    p.add_argument('--seed',type=int,default=None)
    p.add_argument('--n',type=int,default=80)
    p.add_argument('--steps',type=int,default=900)
    p.add_argument('--save',default='checkpoints/twm_v24_retrained.pt')
    p.add_argument('--json',default='results_v24/repeat_benchmark.json')
    args=p.parse_args()
    os.chdir(ROOT)
    if args.test:argv=[sys.executable,'-m','pytest','tests','-q']
    elif args.train:
        argv=[sys.executable,'-m','twm_v24.train','--steps',str(args.steps),'--save',args.save]
        if args.seed is not None:argv+=['--seed',str(args.seed)]
    else:
        argv=[sys.executable,'-m','twm_v24.benchmark','--n',str(args.n),'--json',args.json]
        if args.seed is not None:argv+=['--seed',str(args.seed)]
    return subprocess.call(argv,env={**os.environ,'PYTHONPATH':str(ROOT)})

if __name__=='__main__':raise SystemExit(main())
