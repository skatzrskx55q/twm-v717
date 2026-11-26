"""Simple external-observation demo, no Colab needed."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from twm_v30.model import load
from twm_v33.active import ActiveWorldLearner
from twm_v33.data import generate

def main():
    torch.set_num_threads(1)
    ep=generate(333333,n_hypotheses=4,n_probes=7,split='demo')
    agent=ActiveWorldLearner(load(),ep.initial,ep.hypotheses,ep.probes)
    print('Start:',agent.summary()['hypotheses'])
    for i in range(4):
        if agent.best()[1]>=.95:break
        proposal=agent.suggest(budget=10.)
        if proposal.probe is None:break
        # EXTERNAL environment response (demo fixture only).
        observed=ep.measure(proposal.probe)
        status=agent.observe(proposal.probe,observed)
        print(f'Probe {i+1}: {proposal.probe.name} expected_gain={proposal.expected_information:.3f}',
              f'status={status} posterior={agent.summary()["hypotheses"]}')
    print('Truth:',ep.hypotheses[ep.truth_index].name,'Best:',agent.best())

if __name__=='__main__':main()
