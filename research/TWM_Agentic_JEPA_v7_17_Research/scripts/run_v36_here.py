"""Fast self-contained CPU smoke example for the v3.6 pretrained modules."""
from __future__ import annotations
from pathlib import Path
import sys
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from twm_v36.data import generate   # demo data ONLY: uses training/evaluation oracle
from twm_v36.model import load,load_guard,induce
from twm_v36.active import OnlineEvidenceSession
from twm_v34.induce import _candidate_key

def main():
    torch.set_num_threads(1)
    a=load(ROOT/'checkpoints/twm_v36_effect.pt')
    g=load_guard(ROOT/'checkpoints/twm_v36_guard.pt')
    ep=generate(360612,effect_count=8, n_conditions=2, n_success=8,n_failure=6)
    observed=ep.observations  # hidden true rule not passed to inference
    result=induce(observed,a,g)
    print('v3.6 status:',result.status)
    print('Observed effect candidates:',len(result.effect_probabilities))
    print('Selected effects:',result.proposed_effect_count)
    print('Exact simulated hidden rule (evaluation only):',
          result.rule is not None and _candidate_key(result.rule)==_candidate_key(ep.truth))
    session=OnlineEvidenceSession(a,g,observed,min_successful_attempts=12)
    request=session.next_request()
    print('External follow-up requested:',request.reason if request else None)
    print('NOTE: A proposed probe is NEVER executed inside model inference.')
if __name__=='__main__':main()
