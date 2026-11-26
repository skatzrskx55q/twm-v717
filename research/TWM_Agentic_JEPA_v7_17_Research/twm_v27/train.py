"""Reproducible CPU training, no pretrained checkpoints required."""
from __future__ import annotations
import argparse,json,random,time
from pathlib import Path
import torch
from torch.nn import functional as F
from .model import CausalEffectSelector
from .data import make_trial


def train(steps=2500,seed=27001,hidden=48,lr=.002,
          checkpoint='checkpoints/twm_v27_multiobs.pt',
          history='checkpoints/twm_v27_multiobs.history.json',verbose=True):
    torch.set_num_threads(1)
    rng=random.Random(seed);torch.manual_seed(seed)
    model=CausalEffectSelector(hidden=hidden)
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.0001)
    hist=[];tic=time.monotonic()
    for it in range(steps):
        is_paired=(rng.random()<.45)
        nacted=rng.randint(3,7)
        mode = rng.choices(['standard','dense','shifted','control_copy'],[.35,.25,.3,.1])[0]
        trial=make_trial(rng,split='train',acted=nacted,
                         controls=nacted if is_paired else rng.randint(1,5),noises=rng.randint(4,12),
                         causal=rng.randint(1,3),seen_prob=rng.uniform(.72,1),
                         difficulty=mode,paired=is_paired)
        pats, logits=model(trial.observations)
        labels=torch.tensor([float(p in trial.causal_patterns) for p in pats])
        if not len(labels):continue
        # Causal effects are sparse; weight positives without assuming how many.
        pos=((1-labels).sum()+1)/(labels.sum()+1)
        loss=F.binary_cross_entropy_with_logits(logits,labels,
                              pos_weight=pos.clamp(1.,5.))
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2)
        opt.step()
        if (it+1)%max(1,steps//10)==0:
            item={'step':it+1,'loss':round(float(loss.detach()),5),
                  'seconds':round(time.monotonic()-tic,2)}
            hist.append(item)
            if verbose:print(item,flush=True)
    path=Path(checkpoint);path.parent.mkdir(parents=True,exist_ok=True)
    torch.save({'version':'twm_v27_multiobs','hidden':hidden,'state_dict':model.state_dict(),
                'seed':seed,'steps':steps,'scope':'direct-action-roles-only'},path)
    Path(history).write_text(json.dumps(hist,ensure_ascii=False,indent=2),encoding='utf8')
    return model,hist

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--steps',type=int,default=2500)
    parser.add_argument('--seed',type=int,default=27001)
    args=parser.parse_args()
    train(steps=args.steps,seed=args.seed)
