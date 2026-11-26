"""Real PyTorch training of the behavioral pair scorer on independent random functions."""
import argparse,json,random
from pathlib import Path
import torch
from torch.nn import functional as F
from .model import BehavioralCorrespondenceNet,pair_features,INPUT_DIM

def train(seed=41001,steps=1200,output='checkpoints/twm_v410_behavior.pt'):
    torch.set_num_threads(1);torch.manual_seed(seed);rng=random.Random(seed)
    net=BehavioralCorrespondenceNet();opt=torch.optim.AdamW(net.parameters(),lr=.002)
    history=[]
    for step in range(steps):
        x=[];y=[]
        for i in range(192):
            src=tuple(rng.randrange(2) for _ in range(8))
            positive=i%2==0
            if positive:dst=src
            else:
                dst=list(src);n=rng.choice((1,1,2,2,3,4,6))
                for j in rng.sample(range(8),n):dst[j]=1-dst[j]
                dst=tuple(dst)
            keep=rng.sample(range(8),rng.randrange(1,9))
            observed={j:dst[j] for j in keep}
            x.append(pair_features(src,observed));y.append(float(positive))
        x=torch.stack(x);y=torch.tensor(y)
        logits=net(x);loss=F.binary_cross_entropy_with_logits(logits,y)
        opt.zero_grad();loss.backward();opt.step()
        if step%150==0 or step==steps-1:
            with torch.no_grad():
                accuracy=((logits.sigmoid()>.5)==(y>.5)).float().mean().item()
            history.append({'step':step+1,'loss':round(loss.item(),4),'batch_accuracy':round(accuracy,4)})
    p=Path(output);p.parent.mkdir(parents=True,exist_ok=True)
    torch.save({'version':'v410','features':INPUT_DIM,'hidden':net.hidden,'state_dict':net.state_dict()},p)
    info={'seed':seed,'steps':steps,'contexts':8,
          'training_families':'random binary 3-condition truth vectors, not named gate catalogue',
          'observation_counts':'1..8','history':history}
    p.with_suffix(p.suffix+'.train.json').write_text(json.dumps(info,indent=2),encoding='utf8')
    return info

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--steps',type=int,default=1200)
    ap.add_argument('--seed',type=int,default=41001);ap.add_argument('--out',default='checkpoints/twm_v410_behavior.pt')
    args=ap.parse_args();print(json.dumps(train(args.seed,args.steps,args.out),indent=2))
