"""Independent comparison with matched synthetic seeds and transparent baselines."""
import argparse,json,random
from pathlib import Path
import torch
from .data import episode,indirect_episode
from .graph_train import load as load_graph
from .train import load as load_simple
from .baselines import noop,deterministic_role_copy,deterministic_one_hop_copy


def measure(simple,graph,seed=991010,n=200):
    rng=random.Random(seed)
    groups=[
      ('direct_ar2',lambda:episode(rng,'heldout',arity=2,add_count=2,remove_count=2,noise_count=2,valid=True)),
      ('direct_ar4_noisy',lambda:episode(rng,'heldout',arity=4,add_count=3,remove_count=3,noise_count=8,valid=True)),
      ('one_hop',lambda:indirect_episode(rng,'heldout',reverse=False,hops=1)),
      ('one_hop_reversed',lambda:indirect_episode(rng,'heldout',reverse=True,hops=1)),
      ('two_hop_untrained',lambda:indirect_episode(rng,'heldout',reverse=False,hops=2)),
      ('invalid_noop',lambda:episode(rng,'heldout',arity=4,noise_count=4,valid=False))]
    results=[]
    for name,generate in groups:
        correct=dict(simple=0,graph=0,noop=0,role_copy_upper_bound=0,onehop_join_upper_bound=0)
        for _ in range(n):
            task=generate()
            trial=dict(simple=simple.predict(task.demonstration,task.target,task.action)[0],
                       graph=graph.predict(task.demonstration,task.target,task.action)[0],
                       noop=noop(task),role_copy_upper_bound=deterministic_role_copy(task),
                       onehop_join_upper_bound=deterministic_one_hop_copy(task))
            for k,w in trial.items():correct[k]+=int(w.facts==task.truth.facts)
        results.append({'group':name,'n':n,'exact_counts':correct,
                        'exact_fractions':{k:v/n for k,v in correct.items()}})
        print(name,correct,flush=True)
    return {'seed':seed,'n_each':n,'results':results,
            'limitations':['All heldout names are independent random strings; relation grammar is still the same.',
             'Deterministic controls consume GROUND-TRUTH validity labels and thus represent upper-bound edit controls.',
             'One-hop joining is sufficient for most supported examples, so neural performance alone is not proof of causal generalization.',
             'The two-hop family deliberately falls outside graph decoder training.']}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--n',type=int,default=200)
    p.add_argument('--seed',type=int,default=991010)
    p.add_argument('--json',default='results_v23/benchmark.json')
    z=p.parse_args();torch.set_num_threads(min(torch.get_num_threads(),2))
    result=measure(load_simple(),load_graph(),z.seed,z.n)
    path=Path(z.json);path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf8')
if __name__=='__main__':main()
