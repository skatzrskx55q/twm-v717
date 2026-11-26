"""v5.7 fast reproducible smoke demo: sparse/adaptive + known failure."""
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from twm_v56.pair_scenarios import key_door_world
from twm_v56.pair_teacher import reference_next_pair  # EVALUATION ONLY
from twm_v57.evaluate import load_models
from twm_v57.train import extra_distractors
from twm_v57.sparse_inference import predict_sparse


def main():
    torch.set_num_threads(1)
    model,retriever=load_models(60)
    records=[]
    for name,keys,doors,distractors in [('ordinary',5,5,0),('87_entities',3,3,80),('crowded_25',12,12,0)]:
        seed=113_400_000
        w,a=key_door_world(seed,keys=keys,doors=doors)
        w=extra_distractors(w,seed,distractors)
        gold=reference_next_pair(w,a)
        for adaptive in (False,True):
            pred,meta=predict_sparse(model,retriever,w,a,adaptive=adaptive,budget=6)
            records.append({'scenario':name,'adaptive':adaptive,
                  'exact':pred.facts==gold.facts,'world_entities':len(w.entities),
                  'proposed_bindings':meta['proposed_bindings'],
                  'candidate_rows':meta['pair_count']})
    print(json.dumps(records,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
