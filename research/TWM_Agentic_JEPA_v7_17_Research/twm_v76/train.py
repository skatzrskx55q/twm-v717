"""Reproducible training and serialization for multi-law arbitration.
Teacher supervision and reference selection exist only in this training module.
"""
import argparse,random,time,json
from pathlib import Path
import torch
from torch.nn import functional as F
from twm_v75.train import load as load_base
from twm_v75.world import truth,numeric_legal,enumerate_bindings
from .model import ConflictArbitrator,PriorityLinearArbitrator
from .world import make_case,reference_winner,single_cases

def annotate(m):
    winner=reference_winner(m)
    locations=[];valid=[]
    for j,c in enumerate(single_cases(m)):
        for k,(u,v,w) in enumerate(enumerate_bindings(c)):
            locations.append((j,k));valid.append(float(truth(c.law.expr,c,u,v,w) and numeric_legal(c,u,v)))
    idx=locations.index(winner) if winner is not None else len(locations)
    return torch.tensor(valid).float(),idx

def sample(seed,domain,heldout=False,n=6,laws=3,amount_ood=False,priority_ood=False):
    return make_case(seed,domain,n,laws,heldout,amount_ood,seed%5==0,priority_ood)

def cached_dataset(model,start,count,domain='train_v76',**kw):
    dataset=[];counts=dict(noop=0,has_winner=0,conflicts=0)
    for k in range(count):
        m=sample(start+k,domain,**kw)
        feat,priority,locations=model.features(m)
        val,idx=annotate(m)
        assert len(val)==len(locations)
        counts['noop' if idx==len(locations) else 'has_winner']+=1
        counts['conflicts']+=int(val.sum().item()>1)
        dataset.append((feat,priority,val,idx))
    return dataset,counts

def load(path,base_path='checkpoints_v75/checkpoint_751.pt'):
    d=torch.load(path,map_location='cpu',weights_only=True)
    base=load_base(d.get('base_checkpoint',base_path))
    model=(PriorityLinearArbitrator if d.get('architecture')=='linear_priority' else ConflictArbitrator)(base,width=d['width'])
    model.load_state_dict(d['model']);model.eval()
    return model

def train(seed=761,steps=600,worlds=650,width=40,lr=.002,
          base_path='checkpoints_v75/checkpoint_751.pt',out='checkpoints_v76',architecture='linear_priority'):
    torch.set_num_threads(1);random.seed(seed);torch.manual_seed(seed)
    t0=time.monotonic();rng=random.Random(seed*101)
    model=(PriorityLinearArbitrator if architecture=='linear_priority' else ConflictArbitrator)(load_base(base_path),width)
    data,distribution=cached_dataset(model,seed*100000,worlds,domain='training_'+str(seed))
    test,test_distribution=cached_dataset(model,seed*100000+60000,130,domain='validation_'+str(seed))
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=lr,weight_decay=.0001)
    logs=[];best=float('inf');best_weights=None
    for step in range(steps):
        model.train();optimizer.zero_grad();total_loss=0
        for j in range(12):
            feats,priorities,valid,target=data[rng.randrange(len(data))]
            scores,vl=model.logits(feats,priorities)
            # Exact winner supervision plus independent validity prevents
            # the arbitration head learning mere max-priority guessing.
            posweight=1+14*valid
            loss=F.cross_entropy(scores.view(1,-1),torch.tensor([target]))+ .33*(F.binary_cross_entropy_with_logits(vl,valid,reduction='none')*posweight).sum()/posweight.sum()
            (loss/12).backward();total_loss+=float(loss.detach())
        torch.nn.utils.clip_grad_norm_(model.parameters(),4)
        optimizer.step()
        if step%60==0 or step==steps-1:
            model.eval();correct=0;vtotal=0
            with torch.no_grad():
                for feats,priorities,valid,target in test:
                    scores,vl=model.logits(feats,priorities)
                    correct+=int(int(scores.argmax())==target)
                    vtotal+=int(((vl.sigmoid()>.5)==(valid>.5)).sum())
            acc=correct/len(test)
            logs.append(dict(step=step,train_loss=round(total_loss/12,4),validation_choice=f'{correct}/{len(test)}',validation_candidate_accuracy=round(vtotal/sum(len(x[2]) for x in test),5)))
            if (1-acc)<best:
                best=(1-acc)
                best_weights={k:v.detach().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best_weights);model.eval()
    out=Path(out);out.mkdir(exist_ok=True,parents=True)
    path=out/f'checkpoint_{seed}.pt'
    torch.save(dict(model=model.state_dict(),width=width,seed=seed,steps=steps,worlds=worlds,base_checkpoint=base_path,architecture=architecture,
                    trained_priority_values=[0,1,2],trained_laws=3,pretrained_v75_base_frozen=True),path)
    report=dict(seed=seed,steps=steps,worlds=worlds,seconds=round(time.monotonic()-t0,2),train_distribution=distribution,validation_distribution=test_distribution,logs=logs,chosen_best_validation_error=best)
    (out/f'train_{seed}.json').write_text(json.dumps(report,indent=2))
    return model,report

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,default=761);ap.add_argument('--steps',type=int,default=600);ap.add_argument('--worlds',type=int,default=650);ap.add_argument('--out',default='checkpoints_v76');a=ap.parse_args()
    _,r=train(a.seed,a.steps,a.worlds,out=a.out);print(json.dumps(r['logs'][-1]))
