"""Single offline entry point for TWM v2.3 experimental development.

From the extracted project root:
    python scripts/run_v23_here.py --test --benchmark
    python scripts/run_v23_here.py --retrain  # creates NEW checkpoints; keeps shipped baseline
"""
import argparse,subprocess,sys
from pathlib import Path


def command(*argv):
    print('>', ' '.join(argv),flush=True)
    subprocess.run(argv,check=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--test',action='store_true')
    p.add_argument('--benchmark',action='store_true')
    p.add_argument('--retrain',action='store_true')
    p.add_argument('--n',type=int,default=200)
    a=p.parse_args()
    if not (a.test or a.benchmark or a.retrain):
        a.test=True;a.benchmark=True
    if a.test:command(sys.executable,'-m','pytest','-q','tests')
    if a.retrain:
        command(sys.executable,'-m','twm_v23.train','--steps','3000',
                '--save','checkpoints/twm_v23_retrained_effect_decoder.pt')
        command(sys.executable,'-m','twm_v23.graph_train','--steps','1600',
                '--save','checkpoints/twm_v23_retrained_graph_pointer.pt')
    if a.benchmark:
        for seed in (991010,991011):
            command(sys.executable,'-m','twm_v23.benchmark','--n',str(a.n),
                    '--seed',str(seed),'--json',f'results_v23/reproduced_{seed}.json')

if __name__=='__main__':main()
