"""Tiny diagnostic demo; synthetic test-data oracle is never passed to model."""
import random
from twm_v25.train import load
from twm_v25.data import multi_hop_episode
from twm_v25.stress import twin_endpoint_episode


def main():
    model=load()
    task=multi_hop_episode(random.Random(25025),split='demo_v25',hops=7,distractors=3)
    out,valid,p,diagnostics=model.predict_audited(task.demonstration,task.target,task.action)
    print('Long route: valid=',valid,'p=',round(p,4),diagnostics,
          '\nexact=',out.facts==task.truth.facts)
    task,chosen,twin=twin_endpoint_episode(random.Random(25026),split='demo_v25',hops=7,marker=False)
    out,valid,p,diagnostics=model.predict_audited(task.demonstration,task.target,task.action)
    print('Indistinguishable twin:',diagnostics['status'],'abstentions=',len(diagnostics['abstained_edits']))
if __name__=='__main__':main()
