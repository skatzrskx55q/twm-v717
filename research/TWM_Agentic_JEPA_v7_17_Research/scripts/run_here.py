"""Local CPU regression suite. Run: python scripts/run_here.py [--train --steps 300]."""
import argparse, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def run(*args):
    print('RUN:', ' '.join(map(str,args)),flush=True)
    subprocess.run([str(arg) for arg in args],cwd=ROOT,check=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--train',action='store_true')
    ap.add_argument('--steps',type=int,default=300)
    ap.add_argument('--samples',type=int,default=100)
    args=ap.parse_args()
    ckpt='checkpoints/twm_v2.pt'
    run(sys.executable,'-m','pytest','-q','tests')
    if args.train:
        ckpt='checkpoints/twm_local_cpu.pt'
        run(sys.executable,'-m','twm_v2.train','--steps',args.steps,
            '--device','cpu','--save',ckpt)
    run(sys.executable,'-m','twm_v2.evaluate','--checkpoint',ckpt,
        '--n',args.samples,'--pairs',args.samples,'--episodes','12',
        '--json','results_local/eval.json')
    run(sys.executable,'-m','twm_v2.stress','--checkpoint',ckpt,
        '--n',args.samples,'--json','results_local/stress.json')
    print('DONE: inspect results_local/eval.json and results_local/stress.json',flush=True)

if __name__=='__main__':main()
