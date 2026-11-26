"""Learn individual effect evidence from synthetic supervised episodes.

Training labels use hidden oracle rules; inference never loads the oracle. No
fixed limit on number of simultaneously true effects in model architecture.
"""
from __future__ import annotations
import argparse,random,time,copy,json
from pathlib import Path
import torch
from torch.nn import functional as F
from .data import generate
from .model import EffectEvidenceNet,effects_evidence,save


def make_dataset(n,seed,max_effects=5,confound_fraction=.35):
    rng=random.Random(seed);result=[];stats={'missing_true_effects':0,'episodes':n}
    for i in range(n):
        effects=1+(i%max_effects)
        ep=generate(seed+i*59,effect_count=effects,force_arity=2+(i%3),
           challenge=i%3!=0,correlated_noise=rng.random()<confound_fraction,
           n_success=rng.choice((4,5,6,8,12)), n_failure=rng.choice((3,4,6)),
           n_controls=rng.choice((3,5,7)))
        ev=effects_evidence(ep.observations)
        truth={('add',a) for a in ep.truth.additions}|{('remove',a) for a in ep.truth.removals}
        candidate=set(ev.templates)
        stats['missing_true_effects']+=len(truth-candidate)
        label=torch.tensor([int(x in truth) for x in ev.templates],dtype=torch.float32)
        result.append((ev.features,label,effects))
    return result,stats

@torch.no_grad()
def evaluate(model,data,threshold=.5):
    model.eval();correct=0;count=0;per_count={}; tp=fp=fn=0
    for feats,labels,k in data:
        pred=(torch.sigmoid(model(feats))>=threshold).to(dtype=torch.float32)
        good=int(torch.equal(pred,labels));correct+=good;count+=1
        a=per_count.setdefault(k,[0,0]);a[0]+=good;a[1]+=1
        tp+=int(((pred==1)&(labels==1)).sum())
        fp+=int(((pred==1)&(labels==0)).sum())
        fn+=int(((pred==0)&(labels==1)).sum())
    return {'exact_effect_sets':correct,'n':count,
            'accuracy':correct/max(count,1),'per_effect_count':{str(k):v for k,v in per_count.items()},
            'precision':tp/max(tp+fp,1),'recall':tp/max(tp+fn,1)}


def train(n=520,epochs=22,seed=36,max_train_effects=5,width=32,
          out='checkpoints/twm_v36_effect.pt'):
    torch.set_num_threads(1);torch.manual_seed(seed);random.seed(seed)
    start=time.time()
    training,tstats=make_dataset(n,650000+seed*1000,max_train_effects)
    validation,vstats=make_dataset(110,760000+seed*1000,max_train_effects)
    model=EffectEvidenceNet(width)
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=0.0001)
    best=-1;best_state=None;best_threshold=.5;history=[]
    for epoch in range(epochs):
        rng=random.Random(seed+epoch)
        indices=list(range(n));rng.shuffle(indices)
        model.train();loss_sum=0
        for ix in indices:
            x,y,_=training[ix]
            logits=model(x)
            # Preserve true and false effect contributions on an episode basis.
            loss=F.binary_cross_entropy_with_logits(logits,y)
            opt.zero_grad();loss.backward();opt.step();loss_sum+=loss.detach().item()
        # Choose threshold on validation, not final evaluation.
        val_options=[(.35+i*.025,evaluate(model,validation,.35+i*.025)) for i in range(21)]
        th,res=max(val_options,key=lambda item:(item[1]['accuracy'],-abs(item[0]-.5)))
        history.append({'epoch':epoch+1,'loss':round(loss_sum/n,4),
                        'validation':res['accuracy'],'threshold':th})
        if res['accuracy']>best:
            best=res['accuracy'];best_state=copy.deepcopy(model.state_dict());best_threshold=th
        if (epoch+1)%5==0 or epoch==0:
            print('epoch',epoch+1,'train_loss',round(loss_sum/n,4),
                  'val_exact',round(res['accuracy'],4),'threshold',round(th,3),flush=True)
    model.load_state_dict(best_state)
    p=Path(out);p.parent.mkdir(parents=True,exist_ok=True);save(model,p)
    report={'seed':seed,'train_episodes':n,'epochs':epochs,'max_train_effects':max_train_effects,
            'validation_episodes':len(validation),'threshold':best_threshold,
            'validation':evaluate(model,validation,best_threshold),
            'train_missing_effects':tstats['missing_true_effects'],
            'validation_missing_effects':vstats['missing_true_effects'],
            'history':history,'seconds':round(time.time()-start,2)}
    p.with_suffix('.train.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    return report

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--n',type=int,default=520)
    parser.add_argument('--epochs',type=int,default=22);parser.add_argument('--seed',type=int,default=36)
    args=parser.parse_args();print(json.dumps(train(n=args.n,epochs=args.epochs,seed=args.seed),indent=2))
