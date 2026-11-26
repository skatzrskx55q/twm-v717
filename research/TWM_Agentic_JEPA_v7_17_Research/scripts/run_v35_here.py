"""Offline demonstration: neural hypotheses and a *proposed*, not executed experiment.

The synthetic observation generator is used to supply previously seen facts.
Neither this script nor the inference core observes the hidden rule or asks an
oracle for the next state. A real experiment requires an external environment.
"""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from twm_v35.data import generate
from twm_v35.model import load,predict_hypotheses
from twm_v35.experiments import make_probes,CounterfactualExplorer
from twm_v30.model import load as load_transition


def run():
    torch.set_num_threads(1)
    ep=generate(358802,effect_count=3,force_arity=3,correlated_noise=True)
    ranker=load('checkpoints/twm_v35_set.pt')
    hypotheses,n=predict_hypotheses(ep.observations,ranker,top_k=5)
    candidates=[rule for _,rule in hypotheses]
    planner=CounterfactualExplorer(load_transition(),candidates,
                                   make_probes(ep.observations,candidates))
    proposal=planner.suggest()
    print(json.dumps({'hypotheses_proposed':n,
                      'top_candidate_effect_count':len(candidates[0].additions)+len(candidates[0].removals),
                      'candidate_count_used_for_next_probe':len(candidates),
                      'experiment_status':proposal.status,
                      'proposed_experiment':proposal.probe.name if proposal.probe else None,
                      'expected_information_bits':round(proposal.information_bits,4),
                      'next_step':'Execute probe in an EXTERNAL world and call planner.observe(probe, observed_outcome).'},
                     ensure_ascii=False,indent=2))

if __name__=='__main__':run()
