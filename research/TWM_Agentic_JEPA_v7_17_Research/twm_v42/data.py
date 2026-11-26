"""Only training/evaluation tasks with hidden law; inference never imports this."""
import numpy as np, torch
from twm_v41.data import batch, make_episode


def episodes(seed,n_episodes,n_range=(3,5),support_range=(6,18),kind='train',noise=.02):
    rng=np.random.default_rng(seed)
    result=[]
    for _ in range(n_episodes):
        n=int(rng.integers(n_range[0],n_range[1]+1))
        high=min(support_range[1],(1<<n)-1)
        low=min(support_range[0],high)
        k=int(rng.integers(low,high+1))
        result.append(make_episode(rng,n,k,kind,noise=noise))
    return result


def stack(episodes):
    """Batch variable-sized episodes; the truth tensor is only used by trainer/eval."""
    N=len(episodes); K=max(len(e[1]) for e in episodes)
    X=torch.zeros(N,K,8);Y=torch.zeros(N,K);M=torch.zeros(N,K)
    Q=torch.zeros(N,8);ns=torch.zeros(N,dtype=torch.long);T=torch.zeros(N)
    for i,(x,y,q,n,t,*_) in enumerate(episodes):
        k=len(y)
        X[i,:k]=torch.as_tensor(x);Y[i,:k]=torch.as_tensor(y)
        M[i,:k]=1;Q[i]=torch.as_tensor(q);ns[i]=n;T[i]=t
    return X,Y,M,Q,ns,T
