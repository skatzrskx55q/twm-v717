"""CPU training for noisy repeated-evidence scoring; unrelated held-out worlds."""
import argparse,json,random
from pathlib import Path
import torch
from torch.nn import functional as F
from .model import RepeatEvidenceNet,repeat_features,FEATURE_DIM

def batch(rng,size):
    xs=[];ys=[]
    for i in range(size):
        source=tuple(rng.randrange(2) for _ in range(8))
        match=bool(i%2)
        target=list(source)
        if not match:
            for j in rng.sample(range(8),rng.randrange(1,5)):target[j]=1-target[j]
        noise=rng.choice((0.,.03,.05,.08,.10,.15))
        observations={}
        for j in rng.sample(range(8),rng.randrange(1,9)):
            observations[j]=[target[j]^(rng.random()<noise) for _ in range(rng.randint(1,4))]
        xs.append(repeat_features(source,observations));ys.append(float(match))
    return torch.stack(xs),torch.tensor(ys)

def train(seed=41101,steps=850,output='checkpoints/twm_v411_reliability.pt'):
    torch.set_num_threads(1);torch.manual_seed(seed)
    rng=random.Random(seed);net=RepeatEvidenceNet()
    opt=torch.optim.AdamW(net.parameters(),lr=.0015)
    history=[]
    for step in range(steps):
        x,y=batch(rng,128)
        logits=net(x);loss=F.binary_cross_entropy_with_logits(logits,y)
        opt.zero_grad();loss.backward();opt.step()
        if (step+1)%170==0:
            vx,vy=batch(random.Random(seed+91100+step),512)
            with torch.no_grad():
                prob=net(vx).sigmoid();correct=((prob>.5)==(vy>.5)).float().mean().item()
            history.append({'step':step+1,'loss':round(loss.item(),4),
                            'holdout_batch_accuracy':round(correct,4)})
    path=Path(output);path.parent.mkdir(exist_ok=True,parents=True)
    torch.save({'version':'v411','feature_dim':FEATURE_DIM,'hidden':net.hidden,
                'state_dict':net.state_dict()},path)
    # Independent random generator, no worlds in training reused.
    testx,testy=batch(random.Random(seed+199991),3000)
    with torch.no_grad():
        probs=net(testx).sigmoid()
        acc=float(((probs>.5)==(testy>.5)).float().mean().item())
    info={'seed':seed,'steps':steps,'holdout_accuracy':round(acc,4),'history':history,
          'families':'independent random 8-bit response tables, independent measurement noise',
          'role':'secondary neural veto; Bayesian planner NOT trained'}
    path.with_suffix('.pt.train.json').write_text(json.dumps(info,indent=2),encoding='utf8')
    return info
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=41101)
    p.add_argument('--steps',type=int,default=850)
    p.add_argument('--out',default='checkpoints/twm_v411_reliability.pt')
    args=p.parse_args();print(json.dumps(train(args.seed,args.steps,args.out),indent=2))
