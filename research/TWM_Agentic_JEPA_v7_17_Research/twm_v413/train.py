"""CPU meta-training for the amortized neural recognition of causal laws.

Training truths are generated here ONLY. At inference, the network receives
partial probe-result lists, not a law oracle or a completed truth table.
"""
import argparse,json,random
from pathlib import Path
import torch
from torch.nn import functional as F
from .model import LAWS,N_LAWS,ProgramRecognitionNet,observation_features

def batch(rng,size,exclude_xor3=True):
    xs=[];ys=[]
    options=[i for i,x in enumerate(LAWS) if not (exclude_xor3 and x.name=='xor(c0,c1,c2)')]
    for _ in range(size):
        law_idx=rng.choice(options);law=LAWS[law_idx]
        contexts=rng.sample(range(8),rng.randrange(3,8))
        hist={j:[int(law.truth[j]^(rng.random()<rng.choice((0,.03,.07,.12))))
                 for k in range(rng.choice((1,1,2,3)))] for j in contexts}
        xs.append(observation_features(hist));ys.append(law_idx)
    return torch.stack(xs),torch.tensor(ys,dtype=torch.long)

def train(seed=41301,steps=440,out='checkpoints/twm_v413_program.pt'):
    torch.set_num_threads(1);torch.manual_seed(seed)
    rng=random.Random(seed);m=ProgramRecognitionNet();opt=torch.optim.AdamW(m.parameters(),lr=.0014)
    checkpoints=[]
    for i in range(steps):
        x,y=batch(rng,128);loss=F.cross_entropy(m(x),y)
        opt.zero_grad();loss.backward();opt.step()
        if (i+1)%110==0:
            x,y=batch(random.Random(seed+10000+i),1000)
            with torch.no_grad():correct=(m(x).argmax(-1)==y).float().mean().item()
            checkpoints.append({'step':i+1,'loss':round(float(loss.detach()),5),
                                'validation_top1_accuracy':round(correct,4)})
    x,y=batch(random.Random(seed+700101),4000)
    with torch.no_grad():
        logits=m(x);accuracy=float((logits.argmax(-1)==y).float().mean())
        top5=float((logits.topk(5,dim=-1).indices==y[:,None]).any(-1).float().mean())
    path=Path(out);path.parent.mkdir(exist_ok=True,parents=True)
    torch.save({'version':'v413','n_laws':N_LAWS,'hidden':m.hidden,'state_dict':m.state_dict()},path)
    report={'seed':seed,'steps':steps,'unique_laws':N_LAWS,
            'train_excludes_xor3':True,'heldout_top1':round(accuracy,5),
            'heldout_top5':round(top5,5),'history':checkpoints,
            'role':'trained auxiliary amortized hypothesis recognizer; exact Bayesian program posterior and planner are SYMBOLIC'}
    path.with_suffix('.pt.train.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    return report
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=41301);p.add_argument('--steps',type=int,default=440)
    p.add_argument('--out',default='checkpoints/twm_v413_program.pt')
    a=p.parse_args();print(json.dumps(train(seed=a.seed,steps=a.steps,out=a.out),indent=2))
