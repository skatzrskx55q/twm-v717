"""Independent CPU training and validation of the reliability head.

Calibration is intentionally fitted on a held-out split, not on training
examples; evaluation benchmarks use still other independent random seeds.
"""
import argparse,json,random,time
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from twm_v41.train import load as load_base
from .uncertainty import ReliabilityHead,predictor_features,reliable_probability,SplitConformal,ExperienceGuard,self_consistency_score
from .data import episodes,stack
from .baselines import nearest_neighbor_loo_error


def training_data(base,seed,n_samples,kind='train',n_range=(3,5),support_range=(6,18),noise=.02,batch_size=128):
    tasks=episodes(seed,n_samples,kind=kind,n_range=n_range,support_range=support_range,noise=noise)
    feats=[];correct=[];base_p=[];truth=[]
    for i in range(0,len(tasks),batch_size):
        X,y,m,q,n,t=stack(tasks[i:i+batch_size])
        with torch.no_grad():
            logits,var,_=base(X,y,m,q,n)
            feats.append(predictor_features(X,y,m,q,n,logits,var))
            correct.append(((logits>=0)==(t>.5)).float())
            base_p.append(logits.sigmoid());truth.append(t)
    return torch.cat(feats),torch.cat(correct),torch.cat(base_p),torch.cat(truth)


def train(*,seed=4201,train_size=4500,val_size=1800,steps=450,
          out='checkpoints/twm_v42_reliability.pt',base_path='checkpoints/twm_v41_compositional.pt',alpha=.1):
    torch.set_num_threads(1)
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    base=load_base(base_path)
    tic=time.time()
    feats,correct,_,_=training_data(base,seed,train_size)
    # Calibration split independent of training by seed and generation.
    cfeat,_,cbase,ctruth=training_data(base,seed+10001,val_size)
    head=ReliabilityHead()
    opt=torch.optim.AdamW(head.parameters(),lr=.004,weight_decay=.001)
    history=[];rng=np.random.default_rng(seed+17)
    for step in range(steps):
        idx=torch.as_tensor(rng.integers(0,len(feats),size=128))
        logits=head(feats[idx]); tgt=correct[idx]
        loss=F.binary_cross_entropy_with_logits(logits,tgt)
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if (step+1)%max(1,steps//5)==0:
            history.append({'step':step+1,'train_loss':round(float(loss.detach()),5)})
    head.eval()
    with torch.no_grad():
        c_logits=torch.logit(cbase.clamp(1e-6,1-1e-6))
        cal_p=reliable_probability(c_logits,head(cfeat))
    learned_conformal=SplitConformal.fit(cal_p,ctruth,alpha=alpha)
    # Independent per-world consistency threshold; no new-law examples used.
    consistency=[];simple_errors=[]
    consistency_tasks=episodes(seed+10001,350,kind='train',n_range=(3,5),support_range=(6,18),noise=.02)
    for j in range(0,len(consistency_tasks),40):
        x_,y_,m_,q_,n_,_=stack(consistency_tasks[j:j+40])
        consistency.append(self_consistency_score(base,x_,y_,m_,n_))
        simple_errors.append(nearest_neighbor_loo_error(x_,y_,m_,n_))
    guard=ExperienceGuard.fit(torch.cat(consistency),reject_quantile=.95)
    simple_guard=ExperienceGuard.fit(torch.cat(simple_errors),reject_quantile=.95)
    base_conformal=SplitConformal.fit(cbase,ctruth,alpha=alpha)
    path=Path(out);path.parent.mkdir(parents=True,exist_ok=True)
    state={'state_dict':head.state_dict(),'model':'ReliabilityHead','feature_dim':11,
           'seed':seed,'train_size':train_size,'calibration_size':val_size,
           'alpha':alpha,'base_checkpoint':str(base_path),
           'learned_conformal':learned_conformal.__dict__,
           'base_conformal':base_conformal.__dict__,
           'experience_guard':guard.__dict__,
           'simple_baseline_guard':simple_guard.__dict__,
           'training_families':'DNF 1-2 clauses & two-factor XOR, n=3..5'}
    torch.save(state,path)
    report={'train_size':train_size,'independent_calibration_size':val_size,
            'known_calibration_qhat':learned_conformal.qhat,
            'raw_calibration_qhat':base_conformal.qhat,
            'experience_guard_threshold':guard.threshold,
            'nearest_neighbor_baseline_threshold':simple_guard.threshold,
            'experience_guard_calibration_size':guard.calibration_size,
            'calibration_alpha':alpha,'train_correctness_rate':float(correct.mean()),
            'steps':steps,'seed':seed,'seconds':round(time.time()-tic,2),
            'notes':'ID marginal conformal coverage conditional on exchangeability only',
            'history':history}
    path.with_suffix('.train.json').write_text(json.dumps(report,indent=2))
    return head,state,report


def load(path='checkpoints/twm_v42_reliability.pt'):
    ckpt=torch.load(path,map_location='cpu',weights_only=True)
    head=ReliabilityHead();head.load_state_dict(ckpt['state_dict']);head.eval()
    con=SplitConformal(**ckpt['learned_conformal'])
    raw_con=SplitConformal(**ckpt['base_conformal'])
    return head,con,raw_con

def load_guard(path='checkpoints/twm_v42_reliability.pt'):
    ckpt=torch.load(path,map_location='cpu',weights_only=True)
    return ExperienceGuard(**ckpt['experience_guard'])

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--seed',type=int,default=4201);a.add_argument('--steps',type=int,default=450)
    a.add_argument('--train-size',type=int,default=4500);a.add_argument('--calibration-size',type=int,default=1800)
    a.add_argument('--out',default='checkpoints/twm_v42_reliability.pt')
    v=a.parse_args()
    _,_,r=train(seed=v.seed,steps=v.steps,train_size=v.train_size,val_size=v.calibration_size,out=v.out)
    print(json.dumps(r,indent=2))

def load_simple_guard(path='checkpoints/twm_v42_reliability.pt'):
    ckpt=torch.load(path,map_location='cpu',weights_only=True)
    return ExperienceGuard(**ckpt['simple_baseline_guard'])
