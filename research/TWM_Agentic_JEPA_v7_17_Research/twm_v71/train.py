"""Train only on teacher-labeled transitions; inference never uses the teacher."""
import argparse, json, random, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from .world import generate_balanced, encode, target
from .model import MixedRuleTransition

def tensorize(cases):
    a,b,c=zip(*(encode(w) for w in cases))
    targets=torch.tensor(np.array([target(w) for w in cases]),dtype=torch.long)
    return torch.tensor(np.stack(a)),torch.tensor(np.stack(b)),torch.tensor(np.stack(c)),targets

def train(seed,root,steps=1100,count=16000):
    torch.set_num_threads(2)
    random.seed(seed);torch.manual_seed(seed);np.random.seed(seed)
    data=[]
    for i,domain in enumerate(('rooms','factory','warehouse')):
        data.extend(generate_balanced(seed*10+i,count//3,domain=domain,max_clauses=3))
    tensor=tensorize(data)
    model=MixedRuleTransition()
    opt=torch.optim.AdamW(model.parameters(),lr=0.001,weight_decay=1e-4)
    rng=np.random.default_rng(seed+9)
    t0=time.time();history=[]
    for step in range(steps):
        ids=torch.from_numpy(rng.integers(0,len(data),size=384))
        x,m,z,y=[t[ids] for t in tensor]
        logits=model(x,m,z)
        loss=sum(F.cross_entropy(p,y[:,j]) for j,p in enumerate(logits))
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2);opt.step()
        if step % 100 == 0 or step == steps-1:
            with torch.no_grad():
                acc=[float((p.argmax(-1)==y[:,j]).float().mean()) for j,p in enumerate(logits)]
            history.append({'step':step,'loss':round(float(loss),5),'batch_accuracy':acc})
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    torch.save({'model':model.state_dict(),'seed':seed,'steps':steps,'width':64},root/f'checkpoint_{seed}.pt')
    (root/f'train_{seed}.json').write_text(json.dumps({'seed':seed,'examples':len(data),'steps':steps,'training_domains':['rooms','factory','warehouse'],'max_training_amount':3,'max_training_conditions':3,'history':history,'seconds':round(time.time()-t0,2)},indent=2))
    print(json.dumps({'seed':seed,'duration_s':round(time.time()-t0,2),'last':history[-1]}),flush=True)
    return model

def load(path):
    ckpt=torch.load(path,map_location='cpu',weights_only=True)
    model=MixedRuleTransition(width=ckpt['width'])
    model.load_state_dict(ckpt['model']);model.eval();return model

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--seed',type=int,default=710);parser.add_argument('--steps',type=int,default=1100);parser.add_argument('--out',default='checkpoints_v71');parser.add_argument('--count',type=int,default=15999)
    args=parser.parse_args();train(args.seed,args.out,args.steps,args.count)
