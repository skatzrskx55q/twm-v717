"""Evaluation-only repeated-measurement ablation, three sensor calls per config."""
import argparse,json,random
from pathlib import Path
import torch
from twm_v50.train import load
from twm_v50.representation import encode_graphs
from .experiments import world_views
from .adaptive import Observation,majority_observations,LocalFineTunedWorldModel


def run(*,seed=960000,worlds=8,noise=.05,repeats=3,support=24,
       output='results_v51/repeated_noise5.json'):
    torch.set_num_threads(1)
    base,meta=load('checkpoints/jepa.pt')
    result={'config':{'seed':seed,'worlds_per_law':worlds,'noise_per_bit':noise,
         'replicates_per_support_configuration':repeats,'unique_support':support,
         'sensor_calls_per_world':support*repeats},'laws':{}}
    for k,law in enumerate(('toggle','set','parity','clear')):
        scores={'frozen':0,'single_noisy':0,'majority_repeated':0,'queries':0}
        for index in range(worlds):
            n=seed+k*10000+index
            observations,queries=world_views(n,law=law,support_count=support,
                                              query_count=12,noise=0)
            rng=random.Random(n*31+451)
            measured=[]
            first=[]
            for g,truth in observations:
                for j in range(repeats):
                    corrupted=tuple(1-x if rng.random()<noise else x for x in truth)
                    measured.append(Observation(g,corrupted))
                    if j==0:first.append(Observation(g,corrupted))
            collapsed=majority_observations(measured,minimum_repeats=repeats)
            variants=[]
            for samples in (first,collapsed):
                a=LocalFineTunedWorldModel(base,threshold=meta['threshold'],seed=n)
                for o in samples:a.observe(o.before,o.after)
                a.fit(steps=35)
                variants.append(a.model)
            for g,truth in queries:
                feat,edges,_,_,mask=encode_graphs([(g,g.bits)])
                for label,model in zip(('frozen','single_noisy','majority_repeated'),
                                      [base]+variants):
                    predicted,_=model.predict_bits(feat,edges,mask,threshold=meta['threshold'])
                    scores[label]+=tuple(int(v) for v in predicted[0,:len(truth)].tolist())==truth
                scores['queries']+=1
        result['laws'][law]=scores
        print('repeated-noise',law,scores,flush=True)
    Path(output).parent.mkdir(exist_ok=True,parents=True)
    Path(output).write_text(json.dumps(result,indent=2,ensure_ascii=False))
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--worlds',type=int,default=8)
    p.add_argument('--output',default='results_v51/repeated_noise5.json')
    a=p.parse_args();run(worlds=a.worlds,output=a.output)
