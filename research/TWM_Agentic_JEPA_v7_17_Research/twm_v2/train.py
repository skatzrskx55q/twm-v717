"""Reproducible v2 training: original baseline checkpoints are never overwritten."""
import argparse,json,random
from pathlib import Path
import numpy as np
import torch
from .model import TWM_JEPA_V2,loss_components
from .data import sample_example,paired_worlds
from .novel import novel_world
from twm.oracle import step as oracle_step
from twm.schema import World


def fit(steps=600,dim=48,layers=1,lr=.0006,seed=42,pair_ratio=.40,
        save='checkpoints/twm_v2.pt',device='auto',log_every=50,novel_ratio=.25):
    assert 0 <= pair_ratio <= 1 and 0 <= novel_ratio <= 1 and pair_ratio + novel_ratio <= 1
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    torch.set_num_threads(min(4,torch.get_num_threads()))
    rng=random.Random(seed)
    dev=torch.device('cuda' if device=='auto' and torch.cuda.is_available() else
                     ('cpu' if device=='auto' else device))
    model=TWM_JEPA_V2(dim=dim,layers=layers).to(dev)
    optim=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=lr,weight_decay=1e-4)
    history=[]
    for step in range(1,steps+1):
        model.train()
        choice=rng.random()
        paired=choice<pair_ratio
        novel=(pair_ratio <= choice < pair_ratio+novel_ratio)
        if paired:
            if rng.random() < .28:
                pos,action=novel_world(rng,k=0,distractors=rng.randint(4,16),valid=True)
                neg=World(dict(pos.entities),frozenset(pos.facts),{})
                target_pos,_=oracle_step(pos,action)
                target_neg,_=oracle_step(neg,action)
            else:
                pos,neg,action,target_pos,target_neg=paired_worlds(rng)
            rpos=model(pos,action,target_pos); rneg=model(neg,action,target_neg)
            lp,comps=loss_components(rpos,pos,target_pos,True)
            ln,_=loss_components(rneg,neg,target_neg,False)
            gap=rpos['validity']-rneg['validity']
            loss=.5*(lp+ln)+.3*torch.nn.functional.softplus(1-gap)
            comps['cf_margin']=gap.item()
        else:
            if novel:
                # Held-out k=6 is absent from training. Zero-condition rules
                # are included to distinguish 'no rule' from 'empty rule'.
                world,action=novel_world(rng,k=rng.choice((0,1,2,3,4)),
                                         distractors=rng.randint(3,18),
                                         valid=rng.random()<.5)
                target,valid=oracle_step(world,action)
            else:
                world,action,target,valid=sample_example(rng)
            output=model(world,action,target)
            loss,comps=loss_components(output,world,target,valid)
        optim.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        optim.step();model.update_ema()
        row=dict(step=step,loss=float(loss.item()),paired=paired,novel=novel,**comps)
        history.append(row)
        if step==1 or step%log_every==0 or step==steps:
            print(f'{step}/{steps} loss={loss.item():.4f} pair={paired}',flush=True)
    path=Path(save); path.parent.mkdir(parents=True,exist_ok=True)
    torch.save({'model':model.state_dict(),'dim':dim,'layers':layers,'steps':steps,
                'seed':seed,'pair_ratio':pair_ratio,'novel_ratio':novel_ratio,'version':'twm_v2_relational'},path)
    (path.parent/'twm_v2_train_history.json').write_text(json.dumps(history,indent=2),encoding='utf-8')
    return model,history


def load(path='checkpoints/twm_v2.pt',device='cpu'):
    payload=torch.load(path,map_location=device,weights_only=True)
    if payload.get('version')!='twm_v2_relational':
        raise ValueError('Not a v2 checkpoint; original v1 checkpoint must use twm.train.load')
    model=TWM_JEPA_V2(dim=payload['dim'],layers=payload['layers']).to(device)
    model.load_state_dict(payload['model']); model.eval()
    return model


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--steps',type=int,default=600)
    ap.add_argument('--dim',type=int,default=48)
    ap.add_argument('--layers',type=int,default=1)
    ap.add_argument('--lr',type=float,default=.0006)
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--pair-ratio',type=float,default=.40)
    ap.add_argument('--novel-ratio',type=float,default=.25)
    ap.add_argument('--save',default='checkpoints/twm_v2.pt')
    ap.add_argument('--device',default='auto')
    ap.add_argument('--log-every',type=int,default=50)
    fit(**vars(ap.parse_args()))
if __name__=='__main__':main()
