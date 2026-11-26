"""One-command local verification for v2.5; no Colab or network required."""
import argparse,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--test',action='store_true')
    g.add_argument('--train',action='store_true')
    g.add_argument('--benchmark',action='store_true')
    g.add_argument('--stress',action='store_true')
    g.add_argument('--ablation',action='store_true')
    p.add_argument('--steps',type=int,default=650)
    p.add_argument('--n',type=int,default=30)
    p.add_argument('--seed',type=int)
    a=p.parse_args()
    if a.test:cmd=[sys.executable,'-m','pytest','-q','tests']
    elif a.train:cmd=[sys.executable,'-m','twm_v25.train','--steps',str(a.steps)]
    elif a.benchmark:
        cmd=[sys.executable,'-m','twm_v25.benchmark','--n',str(a.n),'--symbolic']
        if a.seed is not None:cmd+=['--seed',str(a.seed)]
    elif a.stress:
        cmd=[sys.executable,'-m','twm_v25.stress_benchmark','--n',str(a.n)]
        if a.seed is not None:cmd+=['--seed',str(a.seed)]
    else:
        cmd=[sys.executable,'-m','twm_v25.ablation','--n',str(a.n)]
        if a.seed is not None:cmd+=['--seed',str(a.seed)]
    print('cwd:',ROOT,'cmd:',cmd,flush=True)
    subprocess.run(cmd,cwd=ROOT,check=True)
if __name__=='__main__':main()
