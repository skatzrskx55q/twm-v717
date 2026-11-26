import argparse,json,random,time
from pathlib import Path
import torch
from .train import load
from .stress import twin_endpoint_episode,pointer_tie


def evaluate(n=50,seed=73501,checkpoint='checkpoints/twm_v25_anytime.pt'):
    torch.set_num_threads(min(2,torch.get_num_threads()))
    model=load(checkpoint)
    rng=random.Random(seed);rows=[];t0=time.perf_counter()
    for hops in (2,4,6,8):
        for marker in (False,True):
            counts={'exact':0,'picked_truth_endpoint':0,'tie_at_1e_5':0,
                    'uncertain_margin_under_0_1':0,'valid':0}
            gaps=[]
            for _ in range(n):
                task,chosen,twin=twin_endpoint_episode(rng,split='stress_'+str(seed),
                                                       hops=hops,marker=marker)
                pred,ok,_=model.predict(task.demonstration,task.target,task.action)
                margin,selected,gate=pointer_tie(model,task)
                counts['exact']+=int(pred.facts==task.truth.facts)
                counts['picked_truth_endpoint']+=int(selected==chosen)
                counts['tie_at_1e_5']+=int(margin<1e-5)
                counts['uncertain_margin_under_0_1']+=int(margin<.1)
                counts['valid']+=int(ok)
                gaps.append(margin)
            row={'hops':hops,'marker':marker,'n':n,'counts':counts,
                 'mean_margin':sum(gaps)/len(gaps),'max_margin':max(gaps)}
            rows.append(row)
            print(hops,marker,counts,'mean_margin',round(row['mean_margin'],4),flush=True)
    return {'seed':seed,'n':n,'rows':rows,'runtime_s':round(time.perf_counter()-t0,1),
      'interpretation': 'Unmarked twins are information-theoretically indistinguishable under node renaming; exact target choice is impossible without additional information. Marker gives identifying evidence. Do not interpret chance success on unmarked as learning.'}


def main():
    p=argparse.ArgumentParser();p.add_argument('--n',type=int,default=50)
    p.add_argument('--seed',type=int,default=73501)
    p.add_argument('--json',default='results_v25/stress.json')
    a=p.parse_args();p=Path(a.json);del a.json
    data=evaluate(**vars(a));p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(data,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
