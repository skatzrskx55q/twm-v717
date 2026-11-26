"""Supervised candidate-edit training. All reference operations isolated here."""
import argparse, json, time, random
from pathlib import Path
import torch
import numpy as np
from torch.nn import functional as F
from .world import world_dataset, encode_pairs, reference_pair
from .model import CandidateEditor

def arrays(cases):
    cc=[];mm=[];ee=[];tt=[]
    for c in cases:
        x,m,z,p=encode_pairs(c)
        cc.append(x);mm.append(m);ee.append(z)
        tt.append(np.array([reference_pair(c,u,v) for u,v in p],dtype=np.int64))
    return (torch.tensor(np.concatenate(cc)),torch.tensor(np.concatenate(mm)),
            torch.tensor(np.concatenate(ee)),torch.tensor(np.concatenate(tt)))

def train(seed,output,steps=1300,worlds=2700,width=80):
    torch.set_num_threads(2)
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    data=[]
    for i,d in enumerate(('rooms','factory','warehouse')):
        data+=world_dataset(seed*100+i,worlds//3,domain=d,n=6)
    X,M,E,Y=arrays(data)
    positive=torch.nonzero(Y[:,0]==1).view(-1)
    negative=torch.nonzero(Y[:,0]==0).view(-1)
    # Hard negatives have all or all-but-one clauses satisfied; include resource
    # boundary failures where all clauses match. This is TRAINING-ONLY mining.
    matches=(((X[:,:,0]-X[:,:,1]).abs()<0.5)*M).sum(-1)
    hard_negative=torch.nonzero((Y[:,0]==0)&(matches>=M.sum(-1)-1)).view(-1)
    if len(hard_negative)<100:raise ValueError('Insufficient hard negatives')
    model=CandidateEditor(width)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=1e-4)
    rng=np.random.default_rng(seed+888)
    history=[];start=time.time()
    for step in range(steps):
        # Equal positive/negative candidate-level samples avoids no-op collapse.
        p=positive[torch.from_numpy(rng.integers(len(positive),size=160))]
        q=negative[torch.from_numpy(rng.integers(len(negative),size=64))]
        qhard=hard_negative[torch.from_numpy(rng.integers(len(hard_negative),size=160))]
        ix=torch.cat((p,q,qhard))
        outs=model(X[ix],M[ix],E[ix])
        loss=sum(F.cross_entropy(logit,Y[ix,j]) for j,logit in enumerate(outs))
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2);opt.step()
        if step%100==0 or step==steps-1:
            pred=torch.stack([z.argmax(-1) for z in outs],-1)
            history.append({'step':step,'loss':round(float(loss),5),'exact_batch':round(float((pred==Y[ix]).all(-1).float().mean()),5)})
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    torch.save({'model':model.state_dict(),'width':width,'seed':seed,'steps':steps},output/f'checkpoint_{seed}.pt')
    (output/f'train_{seed}.json').write_text(json.dumps({'seed':seed,'steps':steps,'worlds':len(data),'train_domains':['rooms','factory','warehouse'],'amounts':[1,2,3],'history':history,'seconds':round(time.time()-start,2)},indent=2))
    return model

def load(path):
    ckpt=torch.load(path,map_location='cpu',weights_only=True)
    model=CandidateEditor(ckpt['width']);model.load_state_dict(ckpt['model']);model.eval();return model

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,default=720);ap.add_argument('--out',default='checkpoints_v72');ap.add_argument('--steps',type=int,default=1300);ap.add_argument('--worlds',type=int,default=2700)
    a=ap.parse_args();print(json.dumps({'done':a.seed,'history':train(a.seed,a.out,a.steps,a.worlds) is not None}))
