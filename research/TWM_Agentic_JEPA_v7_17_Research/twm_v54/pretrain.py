"""Optional auxiliary supervision for match encoder to avoid seed-dependent
all-target firing collapse. Pairwise equality labels are used in TRAINING only;
no symbolic join or grounded condition lookup is used by the predictor.
"""
import random
import torch
from torch.nn import functional as F


def train_fact_match(model, *, seed=0, steps=220, batch=512):
    r=random.Random(seed + 8_700_001)
    optimizer=torch.optim.AdamW(model.fact_match.parameters(),lr=.006)
    trace=[]
    for step in range(steps):
        x=torch.zeros(batch,10)
        y=torch.zeros(batch)
        for i in range(batch):
            arity=r.randint(1,4)
            good=r.random()<.5
            x[i,0]=1.
            x[i,1]=1.
            x[i,2:2+arity]=1.
            x[i,6:6+arity]=1.
            if not good:
                corrupt=r.randrange(arity+2)
                x[i,corrupt if corrupt<2 else corrupt]=0.
            y[i]=float(good)
        logits=model.fact_match(x).squeeze(-1)
        loss=F.binary_cross_entropy_with_logits(logits,y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step%50==0 or step==steps-1:
            trace.append([step,round(loss.item(),6)])
    return trace
