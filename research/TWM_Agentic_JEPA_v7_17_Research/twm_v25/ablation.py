"""Controlled evaluation of depth cap and untrained recurrent scorer.

All models share the exact same input generator and frozen old components;
not an equivalence claim about parameter counts or training budgets.
"""
import random,json,argparse
from pathlib import Path
import torch
from .model import AdaptiveTWMV25
from .train import load
from .data import multi_hop_episode


def evaluate(n=40,seed=75025):
    torch.set_num_threads(min(torch.get_num_threads(),2))
    trained=load(early_stop=False)
    cap4=load(early_stop=False)
    cap4.aligner.max_steps=4
    random_net=AdaptiveTWMV25(max_steps=10,early_stop=False,
                    graph_checkpoint='checkpoints/twm_v23_graph_pointer.pt')
    # Keep other backbone identical to trained; randomize only recurrent aligner.
    random_net.mix.data.copy_(trained.mix)
    random_net.transfer_gate.load_state_dict(trained.transfer_gate.state_dict())
    random_net.eval()
    rng=random.Random(seed);rows=[]
    for depth in range(1,9):
        score={'trained_10':0,'trained_cap4':0,'random_10':0}
        for _ in range(n):
            task=multi_hop_episode(rng,split='ablate_'+str(seed),hops=depth,
                               distractors=rng.randint(2,4),valid=True)
            for key,model in [('trained_10',trained),('trained_cap4',cap4),('random_10',random_net)]:
                predicted,ok,_=model.predict(task.demonstration,task.target,task.action)
                score[key]+=int(predicted.facts==task.truth.facts)
        rows.append({'depth':depth,'n':n,'exact':score})
        print(depth,score,flush=True)
    return {'seed':seed,'n_per_depth':n,'rows':rows,
       'disclaimer':'Same frozen v2.3 components, different trained/shared aligner. 4-step cap is an intentional compute ablation. This does not prove neural advantage over symbolic graph matching.'}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--n',type=int,default=40)
    p.add_argument('--seed',type=int,default=75025)
    p.add_argument('--json',default='results_v25/ablation.json')
    a=p.parse_args();dest=Path(a.json);del a.json
    result=evaluate(**vars(a));dest.parent.mkdir(exist_ok=True,parents=True)
    dest.write_text(json.dumps(result,ensure_ascii=False,indent=2))
