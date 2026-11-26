"""Quick smoke for the earlier frozen network on the new graphs."""
import random,torch
from twm_v48.data import graph_shift_task,MODES
from twm_v47.model import load,transition_predict
m=load('checkpoints/twm_v46_graph.pt')
with torch.no_grad():
    for mode in MODES:
        n=30;ok=0;statuses={}
        for i in range(n):
            t=graph_shift_task(random.Random(48000+i+len(mode)*5000),mode=mode,depth=4,arity=2,effects=1)
            p=transition_predict(m,t.demo,t.target,t.action)
            good=(p.status=='predicted' and p.world.facts==t.expected.facts) if t.mode=='valid' else (p.status!='predicted' and p.world.facts==t.target.facts)
            ok+=good;statuses[p.status]=statuses.get(p.status,0)+1
        print(mode,ok,'/',n,statuses,flush=True)
