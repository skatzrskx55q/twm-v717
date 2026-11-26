"""Demonstrate unknown-law proposal and a prospective v3.0 neural forecast."""
import torch
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from twm.schema import World
from twm_v30.model import load as load_transition,predict
from twm_v34.data import generate  # demo/evaluation environment ONLY
from twm_v34.induce import load_ranker
from twm_v34.explore import OpenWorldExplorer

def main():
    torch.set_num_threads(1)
    ep=generate(34953,challenge=True)
    explorer=OpenWorldExplorer(load_ranker('checkpoints/twm_v34_ranker.pt'),load_transition())
    for obs in ep.observations:explorer.add_observation(obs)
    d=explorer.discover(top_k=3)
    print('status:',d.status, '| candidate hypotheses:',d.generated_count)
    for h,s in zip(d.candidates,d.scores):
        print(' ',h.name,'ranker_score=',round(s,3),'candidate_rule=',h.rules)
    pre,action,ground_truth,valid=ep.held_out[0]
    hypoth=d.candidates[0].rules
    predicted=predict(explorer.transition_model,World(pre.entities,pre.facts,hypoth),action)
    print('Neural future correct:',predicted.valid==valid and predicted.state.facts==ground_truth.facts)
    print('Actual hidden rule not used in inference; oracle only evaluated the demo.')

if __name__=='__main__':main()
