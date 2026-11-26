"""CPU training of neural structural hypothesis ranker (supervised rule labels only during training)."""
from __future__ import annotations
import argparse,json,random
from pathlib import Path
import torch
from torch.nn import functional as F
from .data import generate
from .induce import HypothesisRanker,propose,features,_candidate_key,save_ranker


def encode_episode(ep):
    cand=propose(ep.observations)
    keys=[_candidate_key(x) for x in cand]
    key=_candidate_key(ep.truth)
    if key not in keys:return None
    x=torch.tensor([features(r,ep.observations) for r in cand],dtype=torch.float32)
    return x,keys.index(key)


def make_data(seeds, challenge_fraction=.3, correlated_fraction=.25):
    data=[];miss=0
    for i,s in enumerate(seeds):
        ep=generate(s,challenge=(i%10)<int(challenge_fraction*10),
                    correlated_noise=(i%4)<int(correlated_fraction*4),
                    force_arity=3 if (i%10)<int(challenge_fraction*10) else None)
        result=encode_episode(ep)
        if result is None:miss+=1
        else:data.append(result)
    return data,miss

@torch.no_grad()
def accuracy(model,data):
    model.eval()
    if not data:return 0
    return sum(int(model(x).argmax().item()==y) for x,y in data)/len(data)


def train(n=220,epochs=35,seed=34,out='checkpoints/twm_v34_ranker.pt',
          val_n=70,width=48):
    torch.set_num_threads(min(torch.get_num_threads(),4))
    torch.manual_seed(seed);random.seed(seed)
    train_data,miss=make_data([10000+i*7 for i in range(n)])
    val_data,val_miss=make_data([900000+i*11 for i in range(val_n)])
    model=HypothesisRanker(width)
    opt=torch.optim.AdamW(model.parameters(),lr=0.002,weight_decay=0.0001)
    best=-1;best_state=None;history=[]
    for epoch in range(epochs):
        model.train();order=list(range(len(train_data)));random.Random(seed+epoch).shuffle(order)
        losses=[]
        for ix in order:
            x,y=train_data[ix]
            logits=model(x)
            loss=F.cross_entropy(logits.view(1,-1),torch.tensor([y]))
            opt.zero_grad();loss.backward();opt.step()
            losses.append(loss.item())
        val=accuracy(model,val_data)
        tr=accuracy(model,train_data)
        history.append({'epoch':epoch+1,'loss':round(sum(losses)/len(losses),5),
                        'train_top1':round(tr,4),'val_top1':round(val,4)})
        if val>best:
            best=val;best_state={k:v.detach().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best_state)
    p=Path(out);p.parent.mkdir(parents=True,exist_ok=True)
    save_ranker(model,p)
    report={'training_episode_count':len(train_data),'unrepresentable_train':miss,
            'validation_episode_count':len(val_data),'unrepresentable_val':val_miss,
            'best_validation_top1':best,'final_train_top1':accuracy(model,train_data),
            'seed':seed,'history':history,'epochs':epochs,'width':width,
            'candidate_generation_note':'true rules used as supervision only; no true rule present in observed worlds'}
    p.with_suffix('.train.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    return model,report

if __name__=='__main__':
    pa=argparse.ArgumentParser();pa.add_argument('--n',type=int,default=220)
    pa.add_argument('--epochs',type=int,default=35);pa.add_argument('--seed',type=int,default=34)
    pa.add_argument('--out',default='checkpoints/twm_v34_ranker.pt')
    args=pa.parse_args()
    _,r=train(n=args.n,epochs=args.epochs,seed=args.seed,out=args.out)
    print(json.dumps({k:v for k,v in r.items() if k!='history'},ensure_ascii=False,indent=2))
