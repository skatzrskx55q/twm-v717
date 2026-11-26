"""Independent heldout examples, unknown-context accuracy AND selective coverage.

No ground-truth law ID reaches learned forward. Baselines see exactly the same
support evidence. Deterministic seeds and sample sizes are recorded.
"""
import argparse,json
from pathlib import Path
import numpy as np,torch
from .data import make_episode
from .model import baseline_probability
from .train import load
from .symbolic_baseline import predict as symbolic_predict


def evaluate(*,n_cases=200,seed=4191,n=6,n_obs=14,kind='train',noise=0,
             ckpt='checkpoints/twm_v41_compositional.pt',threshold=0.8):
    torch.set_num_threads(1)
    rng=np.random.default_rng(seed)
    model=load(ckpt)
    predictions=[]; fixed=[];nearest=[];symbolic=[];targets=[];confidences=[];variables=[]
    for _ in range(n_cases):
        (x,y,q,d,t,obs,query,rule)=make_episode(rng,n,n_obs,kind,noise=noise)
        X=torch.from_numpy(x[None]);Y=torch.from_numpy(y[None]);M=torch.ones((1,n_obs));Q=torch.from_numpy(q[None]);N=torch.tensor([n]);
        with torch.no_grad():
            logits,variance,_=model(X,Y,M,Q,N)
            score=float(logits.sigmoid()[0]);prediction=int(score>=.5)
            b=float(baseline_probability(X,Y,Q,N)[0]);bp=int(b>=0)
        # nearest observed context, vote on closest Hamming distance, ties majority
        matches=((x[:,:d]>0)!=(q[:d]>0)).sum(axis=1)
        chosen=y[matches==matches.min()]
        nn=int(chosen.mean()>=0)
        s,_,_=symbolic_predict((x[:,:d]>0).astype(int),(y>0).astype(int),(q[:d]>0).astype(int))
        predictions.append(prediction);fixed.append(bp);nearest.append(nn);symbolic.append(s);targets.append(t)
        confidences.append(max(score,1-score));variables.append(float(variance[0]))
    ys=np.array(targets);p=np.array(predictions);c=np.array(confidences)
    coverage=c>=threshold
    result={'seed':seed,'n_cases':n_cases,'n_conditions':n,'n_observations':n_obs,
            'law_distribution':kind,'noise':noise,'threshold':threshold,
            'all_queries_unobserved':True,
            'learned_exact':int((p==ys).sum()),'learned_accuracy':float((p==ys).mean()),
            'fixed_kernel_exact':int((np.array(fixed)==ys).sum()),
            'fixed_kernel_accuracy':float((np.array(fixed)==ys).mean()),
            'restricted_symbolic_exact':int((np.array(symbolic)==ys).sum()),
            'restricted_symbolic_accuracy':float((np.array(symbolic)==ys).mean()),
            'nearest_neighbor_exact':int((np.array(nearest)==ys).sum()),
            'nearest_neighbor_accuracy':float((np.array(nearest)==ys).mean()),
            'selected':int(coverage.sum()),'selected_correct':int(((p==ys)&coverage).sum()),
            'selected_accuracy':float((p==ys)[coverage].mean()) if coverage.any() else None,
            'abstained':int((~coverage).sum()),'mean_uncertainty_proxy':float(np.mean(variables)),
            'base_rate':float(ys.mean())}
    return result

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--n-cases',type=int,default=200);ap.add_argument('--seed',type=int,default=4191)
    ap.add_argument('--n',type=int,default=6);ap.add_argument('--n-obs',type=int,default=14)
    ap.add_argument('--kind',default='train',choices=['train','ood','dnf','xor','xnor'])
    ap.add_argument('--noise',type=float,default=0);ap.add_argument('--threshold',type=float,default=.8)
    ap.add_argument('--out',default='')
    args=ap.parse_args()
    result=evaluate(n_cases=args.n_cases,seed=args.seed,n=args.n,n_obs=args.n_obs,kind=args.kind,
                    noise=args.noise,threshold=args.threshold)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    if args.out:
        path=Path(args.out);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(result,indent=2))
