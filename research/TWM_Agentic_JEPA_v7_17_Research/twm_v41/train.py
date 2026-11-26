"""CPU training for the restricted compositional probabilistic world-effect module."""
import argparse,json,random,time
from pathlib import Path
import numpy as np, torch
from torch.nn import functional as F
from .data import batch
from .model import NeuralCompositionalPredictor

def train(*, steps=1200,batch_size=64,seed=4101,lr=.008,out='checkpoints/twm_v41_compositional.pt'):
    torch.set_num_threads(1)
    np.random.seed(seed);random.seed(seed);torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    model=NeuralCompositionalPredictor()
    optimizer=torch.optim.Adam(model.parameters(),lr=lr)
    history=[];tic=time.time()
    for step in range(steps):
        (X,y,m,q,n,t),_=batch(rng,batch_size,n_range=(3,5),support_range=(6,17),kind='train',noise=.02)
        optimizer.zero_grad(set_to_none=True)
        logits,variance,point=model(X,y,m,q,n)
        loss=F.binary_cross_entropy_with_logits(logits,t)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5)
        optimizer.step()
        if (step+1)%max(1,steps//6)==0:
            with torch.no_grad():acc=float(((logits>=0)==(t>.5)).float().mean())
            history.append({'step':step+1,'batch_loss':round(loss.item(),4),'batch_accuracy':round(acc,4)})
    path=Path(out);path.parent.mkdir(parents=True,exist_ok=True)
    torch.save({'state_dict':model.state_dict(), 'architecture':'NeuralCompositionalPredictor',
                'meta':{'seed':seed,'steps':steps,'batch_size':batch_size,'n_range':[3,5],
                        'training_law_family':'sparse_dnf_xor2','max_degree':3}},path)
    report={'steps':steps,'seconds':round(time.time()-tic,2),
            'learned_degree_weights':torch.nn.functional.softplus(model.log_kernel_weights).detach().tolist(),
            'ridge':float(torch.nn.functional.softplus(model.log_ridge).detach()), 'history':history,
            'checkpoint':str(path)}
    (path.with_suffix('.train.json')).write_text(json.dumps(report,ensure_ascii=False,indent=2))
    return model,report

def load(path='checkpoints/twm_v41_compositional.pt'):
    checkpoint=torch.load(path,map_location='cpu',weights_only=True)
    model=NeuralCompositionalPredictor()
    model.load_state_dict(checkpoint['state_dict'])
    return model.eval()

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--steps',type=int,default=1200);ap.add_argument('--batch-size',type=int,default=64)
    ap.add_argument('--seed',type=int,default=4101);ap.add_argument('--out',default='checkpoints/twm_v41_compositional.pt')
    args=ap.parse_args();_,r=train(steps=args.steps,batch_size=args.batch_size,seed=args.seed,out=args.out)
    print(json.dumps(r,ensure_ascii=False,indent=2))
