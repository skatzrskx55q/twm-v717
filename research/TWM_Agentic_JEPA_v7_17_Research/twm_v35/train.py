"""Supervised training of permutation-invariant hypothesis ranker.

Truth rules enter ONLY the supervised target. Input observations are rule-free.
All checkpoint selection uses training/validation seeds distinct from benchmarks.
"""
from __future__ import annotations
import argparse,copy,json,random,time
from pathlib import Path
import torch
from torch.nn import functional as F
from twm_v34.induce import _candidate_key
from .data import generate
from .model import SetEvidenceRanker,encode,save


def make_data(n,seed,include_four=True):
    series=[];miss=0;distribution={}
    for i in range(n):
        count=1+(i%(4 if include_four else 3))
        ep=generate(seed+31*i,effect_count=count,force_arity=2+(i%3),
                    correlated_noise=i%5==0,challenge=i%4!=0)
        batch=encode(ep.observations,max_effects=5,max_pool=5)
        mapping={_candidate_key(r):j for j,r in enumerate(batch.candidates)}
        target=mapping.get(_candidate_key(ep.truth))
        if target is None:
            miss+=1;continue
        series.append((batch,target,count))
        distribution[count]=distribution.get(count,0)+1
    return series,miss,distribution

@torch.no_grad()
def evaluate(model,data):
    model.eval()
    acc={}
    for pack,target,count in data:
        correct=int(model(pack).argmax().item()==target)
        d=acc.setdefault(count,[0,0]);d[0]+=correct;d[1]+=1
    return {str(k):{'correct':v[0],'n':v[1],'accuracy':v[0]/v[1]}
            for k,v in sorted(acc.items())}


def train(n=360,epochs=20,seed=35,out='checkpoints/twm_v35_set.pt',width=32,max_train_effects=4):
    torch.set_num_threads(1);torch.manual_seed(seed);random.seed(seed)
    t0=time.time()
    training,miss,train_distribution=make_data(n,seed=350000+seed*900,include_four=max_train_effects>=4)
    validation,v_miss,val_distribution=make_data(80,seed=480000+seed*900,include_four=max_train_effects>=4)
    model=SetEvidenceRanker(width)
    opt=torch.optim.AdamW(model.parameters(),lr=0.0018,weight_decay=.0001)
    best=-1;best_state=None;history=[]
    for epoch in range(epochs):
        model.train();rng=random.Random(seed+epoch);order=list(range(len(training)));rng.shuffle(order)
        total_loss=0
        for ix in order:
            pack,target,_=training[ix]
            logits=model(pack)
            loss=F.cross_entropy(logits.unsqueeze(0),torch.tensor([target]))
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),4)
            opt.step();total_loss+=loss.item()
        accuracy=evaluate(model,validation)
        correct=sum(x['correct'] for x in accuracy.values())
        total=sum(x['n'] for x in accuracy.values())
        fraction=correct/total
        history.append({'epoch':epoch+1,'loss':round(total_loss/len(training),4),
                        'validation_accuracy':round(fraction,4), 'breakdown':accuracy})
        if fraction>best:
            best=fraction;best_state=copy.deepcopy(model.state_dict())
        print(f'epoch={epoch+1} loss={total_loss/len(training):.3f} val={fraction:.3f}',flush=True)
    model.load_state_dict(best_state)
    out=Path(out);out.parent.mkdir(parents=True,exist_ok=True);save(model,out)
    report={'training_episodes':len(training),'training_unrepresentable':miss,
            'training_effect_count':train_distribution,
            'validation_episodes':len(validation),'validation_unrepresentable':v_miss,
            'best_validation_accuracy':best,'validation_breakdown':evaluate(model,validation),
            'seed':seed,'epochs':epochs,'width':width,'wall_seconds':round(time.time()-t0,2),
            'training_effect_counts':list(range(1,max_train_effects+1)),'held_out_effect_count':max_train_effects+1,
            'notes':'true rule used only for supervised labels; independent benchmark seeds'}
    out.with_suffix('.train.json').write_text(json.dumps({'summary':report,'history':history},indent=2))
    return model,report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--n',type=int,default=360)
    p.add_argument('--epochs',type=int,default=20)
    p.add_argument('--seed',type=int,default=35)
    p.add_argument('--out',default='checkpoints/twm_v35_set.pt')
    p.add_argument('--max-train-effects',type=int,choices=(3,4),default=4)
    opts=p.parse_args()
    _,report=train(n=opts.n,epochs=opts.epochs,seed=opts.seed,out=opts.out,max_train_effects=opts.max_train_effects)
    print(json.dumps(report,indent=2))
