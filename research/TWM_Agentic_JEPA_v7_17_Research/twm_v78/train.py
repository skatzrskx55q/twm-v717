"""Supervised subset-energy research. Oracle labels are TRAINING ONLY."""
import json,argparse,random,time
from pathlib import Path
import torch
from torch.nn import functional as F
from .model import JointSetEnergy
from twm_v77.world import SCENARIOS,make_case,reference_joint


def data(model,start,count,scenarios=SCENARIOS,n=7,laws=4,domain='train'):
    records=[];retrieved=0;positives=0;multi=0
    for i in range(count):
        world=make_case(start+i,scenarios[i%len(scenarios)],n=n,laws=laws,domain=domain)
        x,p,prior,loc=model.features(world)
        target=set(reference_joint(world));retrieved+=len(target.intersection(loc));positives+=len(target)
        multi+=len(target)>1
        bitset=sum(1<<j for j,loc_j in enumerate(loc) if loc_j in target)
        records.append((x,p,prior,bitset))
    return records,dict(worlds=count,teacher_positive=positives,retrieved_positive=retrieved,multiple_effect_worlds=multi)


def load(path):
    d=torch.load(path,map_location='cpu',weights_only=True)
    from .parent import load_parent
    m=JointSetEnergy(load_parent(d['parent_path']),d['width'],d['interactions'])
    m.load_state_dict(d['model']);m.eval();return m


def train(seed=781,steps=650,worlds=1800,lr=.002,parent_path='checkpoints_v77/checkpoint_773.pt',
          out='checkpoints_v78',interactions=True):
    torch.set_num_threads(1);torch.manual_seed(seed);random.seed(seed)
    start=time.monotonic();rng=random.Random(seed*11)
    from .parent import load_parent
    model=JointSetEnergy(load_parent(parent_path),width=64,interactions=interactions)
    tr,train_dist=data(model,seed*100000,worlds,domain=f'v78train_{seed}')
    va,val_dist=data(model,seed*100000+60000,300,domain=f'v78valid_{seed}')
    optimizer=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=lr,weight_decay=.0002)
    best=-1;best_state=None;logs=[]
    for step in range(steps):
        model.train();optimizer.zero_grad();total=0.
        for _ in range(16):
            x,p,prior,target=tr[rng.randrange(len(tr))]
            energies=model.energies(x,p,prior)
            loss=F.cross_entropy(energies.unsqueeze(0),torch.tensor([target]))
            # Supervise global exact subset, not independent proposal decisions.
            (loss/16).backward();total+=float(loss.detach())
        torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad),2.)
        optimizer.step()
        if step%50==0 or step==steps-1:
            model.eval();correct=0
            with torch.no_grad():
                for x,p,prior,target in va:
                    correct+=int(int(model.energies(x,p,prior).argmax())==target)
            logs.append(dict(step=step,validation_exact=correct,total=len(va),last_batch_loss=round(total/16,4)))
            if correct>best:
                best=correct;best_state={k:v.clone().detach() for k,v in model.state_dict().items()}
    model.load_state_dict(best_state);model.eval()
    out=Path(out);out.mkdir(exist_ok=True,parents=True)
    torch.save(dict(model=model.state_dict(),width=model.width,interactions=model.interactions,
                    parent_path=parent_path,seed=seed,steps=steps),out/f'checkpoint_{seed}.pt')
    report=dict(seed=seed,steps=steps,worlds=worlds,training=train_dist,validation=val_dist,
        logs=logs,best_validation_exact=best,seconds=round(time.monotonic()-start,3),
        parent_path=parent_path,interactions=interactions)
    (out/f'train_{seed}.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
    return model,report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=781);p.add_argument('--steps',type=int,default=650);p.add_argument('--worlds',type=int,default=1800)
    p.add_argument('--no-interactions',action='store_true');a=p.parse_args()
    m,r=train(a.seed,a.steps,a.worlds,interactions=not a.no_interactions)
    print('BEST',r['best_validation_exact'],'seconds',r['seconds'])
