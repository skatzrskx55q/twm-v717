"""CPU training of v2.8's *effect selector* on remotely grounded examples.

Graph binder remains frozen v2.5; causal effect labels from synthetic trial
may be read HERE only, never by inference. This is fine-tuning on a controlled
formal grammar, not training a general world model end to end.
"""
from pathlib import Path
import argparse,json,random,time
import torch
from torch.nn import functional as F
from .data import make_remote_trial
from .model import load


def prepare(n=500,seed=28001):
    rng=random.Random(seed)
    model=load(selector_variant='v27')
    feats=[];labels=[];family={}
    for i in range(n):
        difficulty=rng.choices(['paired','imperfect','unpaired'],weights=[.45,.4,.15])[0]
        task=make_remote_trial(rng,split=f'train{seed}',hops=rng.randint(1,8),
           pairs=rng.randint(2,4),noise=rng.randint(2,5),
           distractors=rng.randint(0,3),difficulty=difficulty)
        model.binder.reset_cache()
        candidates,x=model.evidence(task.observations)
        positive={(op,atom.pred) for op,atom in task.causal}
        for (_,ed,_,_,_),row in zip(candidates,x):
            feats.append(row.detach().cpu());labels.append(float((ed.operation,ed.atom.pred) in positive))
        family[difficulty]=family.get(difficulty,0)+1
    return torch.stack(feats),torch.tensor(labels).float(),family


def train(episodes=500,epochs=60,lr=3e-4,seed=28001,output='checkpoints/twm_v28_selector.pt'):
    torch.set_num_threads(1);torch.manual_seed(seed)
    t=time.time()
    train_x,train_y,families=prepare(episodes,seed)
    val_x,val_y,_=prepare(max(70,episodes//5),seed+39000)
    model=load(selector_variant='v27').selector
    optimizer=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=1e-4)
    history=[];best_loss=1e9;best=None
    for ep in range(epochs):
        model.train();order=torch.randperm(len(train_y))
        for inds in order.split(128):
            logits=model.net(train_x[inds]).reshape(-1)
            loss=F.binary_cross_entropy_with_logits(logits,train_y[inds])
            optimizer.zero_grad();loss.backward();optimizer.step()
        model.eval()
        with torch.no_grad():
            logits=model.net(val_x).reshape(-1)
            val_loss=F.binary_cross_entropy_with_logits(logits,val_y).item()
            val_accuracy=((logits.sigmoid()>=.5)==(val_y>=.5)).float().mean().item()
        history.append({'epoch':ep+1,'val_loss':round(val_loss,5),'val_candidate_accuracy':round(val_accuracy,5)})
        if val_loss<best_loss:
            best_loss=val_loss;best={k:v.detach().clone() for k,v in model.state_dict().items()}
    saved={'version':'twm_v28_selector_finetune','hidden':48,'state_dict':best,
           'train_seed':seed,'episodes':episodes,'epochs':epochs,
           'val_seed':seed+39000,'train_family_count':families}
    Path(output).parent.mkdir(parents=True,exist_ok=True)
    torch.save(saved,output)
    summary={'train_episodes':episodes,'train_candidates':len(train_y),
             'positive_fraction':round(train_y.mean().item(),4),'validation_candidates':len(val_y),
             'best_val_loss':round(best_loss,5),'last_val_accuracy':history[-1]['val_candidate_accuracy'],
             'seconds':round(time.time()-t,2),'output':output,'history':history}
    Path('results_v28').mkdir(exist_ok=True)
    Path('results_v28/training.json').write_text(json.dumps(summary,indent=2))
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--episodes',type=int,default=500)
    p.add_argument('--epochs',type=int,default=60);p.add_argument('--seed',type=int,default=28001)
    a=p.parse_args();r=train(a.episodes,a.epochs,seed=a.seed)
    print({k:v for k,v in r.items() if k!='history'})
