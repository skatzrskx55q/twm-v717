#!/usr/bin/env python3
"""Self-contained CPU demonstration of provisional inference and active probe."""
import os,sys,json
from pathlib import Path
project=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(project))
import torch
from twm_v41.train import load
from twm_v41.active import propose_probe

if __name__=='__main__':
    torch.set_num_threads(1)
    net=load(project/'checkpoints/twm_v41_compositional.pt')
    # Three context switches. A remote mechanism is ON when switches 0 and 1
    # are both on. Query 110 has NOT been observed.
    experience=[[0,0,0],[0,0,1],[0,1,0],[0,1,1],
                [1,0,0],[1,0,1],[1,1,1]]
    outcomes=[int(x[0] and x[1]) for x in experience]
    query=[1,1,0]
    prediction=net.propose(experience,outcomes,query)
    probe=propose_probe(net,experience,outcomes,[query,[1,0,0],[0,1,1]])
    print(json.dumps({'observed_cases':len(experience),'query':query,
                      'provisional_prediction':prediction,
                      'next_probe':probe,
                      'ground_truth_NOT_USED_IN_INFERENCE':int(query[0] and query[1])},
                     ensure_ascii=False,indent=2))
