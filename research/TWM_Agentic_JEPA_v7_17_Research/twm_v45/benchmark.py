"""Held-out-world tests and a STRONG exact parity-enumeration baseline.

All true laws are contained here/offline, never imported by the inference module.
All models receive the same independent measured support and hidden query states.
No cherry-picking: missing predictions count as abstentions, not successes.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import torch
from .meta import ParityMetaLearner, EvidenceEpisode,parity_features
from .data import make_episode,random_table_episode


def symbolic_parity(x,y,q):
    X,Y,Q=map(torch.from_numpy,(x,y,q))
    n=x.shape[1]
    masks=torch.arange(1<<n)
    corr=(Y[:,None]*parity_features(X,masks)).mean(0).numpy()
    degrees=np.asarray([int(i).bit_count() for i in range(1<<n)])
    # Enumerate both signs; choose hypothesis maximizing measured agreement.
    # Break exact ties in favour of simpler explanation, without consulting truth.
    obj=np.abs(corr)-1e-4*degrees
    best=int(np.argmax(obj)); sign=1 if corr[best]>=0 else -1
    pred=(sign*parity_features(Q,masks[best:best+1]).numpy()[:,0]+1)/2
    return pred, (1+abs(float(corr[best])))/2


def _episode_result(net,x,y,q,target,calculate_v44=False):
    with torch.no_grad():
        X,Y,Q=map(torch.from_numpy,(x,y,q))
        pr,_,corr=net.predict(X,Y,Q)
        probs=pr.cpu().numpy()
        support_fit=float((1+torch.max(corr))/2.)
    states=[('possible_out_of_family_law' if support_fit < .90 else
          'insufficient_evidence' if max(p,1-p)<.70 else 'provisional_hypothesis')
          for p in probs]
    fits=[support_fit]*len(q)
    baseline,bfit=symbolic_parity(x,y,q)
    correct=((probs>=.5)==(target>0)).sum()
    baseline_correct=((baseline>=.5)==(target>0)).sum()
    result={'queries':len(q),'meta_correct':int(correct),
            'symbolic_correct':int(baseline_correct),
            'meta_accept':sum(i=='provisional_hypothesis' for i in states),
            'meta_correct_accepted':int(sum(bool(states[i]=='provisional_hypothesis') and
               bool((probs[i]>=.5)==(target[i]>0)) for i in range(len(q)))),
            'meta_fit':float(np.mean(fits)), 'symbolic_fit':bfit}
    if calculate_v44:
        from twm_v44.repair import EpisodicNeuralRepair,FitConfig
        # No true future labels in local adapter either.
        fit=EpisodicNeuralRepair(x,y,FitConfig(steps=65,order=4))
        v44=fit.probabilities(q)
        result['v44_correct']=int(((v44>=.5)==(target>0)).sum())
    return result


def evaluate(net,seed=45678,worlds=40, v44_sample=12):
    rng=np.random.default_rng(seed)
    categories=[('parity3_seen',8,3,'parity',24,0.),
                ('parity5_heldout',8,5,'parity',32,0.),
                ('parity6_heldout',8,6,'parity',32,0.),
                ('parity7_nine_factors',9,7,'parity',40,0.),
                ('majority5_ood',8,5,'majority',32,0.),
                ('and5_ood',8,5,'and',32,0.),
                ('parity6_noisy_10pct',8,6,'parity',40,.10),
                ('parity6_few_samples',8,6,'parity',8,0.),
                ('random_boolean_ood',8,0,'random',32,0.)]
    rows={}
    for name,n,k,kind,support,noise in categories:
        parts=[]
        for i in range(worlds):
            if kind=='random':x,y,q,t=random_table_episode(rng,n,support,8)
            else:x,y,q,t,_,_=make_episode(rng,n,k,kind,support,8,noise)
            parts.append(_episode_result(net,x,y,q,t,calculate_v44=(i<v44_sample and n<=8)))
        queries=sum(p['queries'] for p in parts)
        accepted=sum(p['meta_accept'] for p in parts)
        rows[name]={
          'worlds':worlds,'queries':queries,
          'meta_correct':sum(p['meta_correct'] for p in parts),
          'symbolic_correct':sum(p['symbolic_correct'] for p in parts),
          'meta_accepted':accepted,
          'meta_correct_accepted':sum(p['meta_correct_accepted'] for p in parts),
          'avg_support_fit':round(float(np.mean([p['meta_fit'] for p in parts])),4),
          'v44_sample_worlds':min(worlds,v44_sample) if n<=8 else 0,
          'v44_correct_sample':sum(p.get('v44_correct',0) for p in parts)
        }
    return {'seed':seed,'training_meta_law_orders':[1,2,3,4],
            'abstentions_not_counted_as_correct':True,
            'v44_only_on_first_n_worlds_per_category':v44_sample,
            'categories':rows}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--weights',default='checkpoints/twm_v45_meta.pt')
    p.add_argument('--seed',type=int,default=45678)
    p.add_argument('--worlds',type=int,default=40)
    p.add_argument('--v44-sample',type=int,default=8)
    p.add_argument('--out',default='experiments/v45/eval_a.json')
    a=p.parse_args()
    model=ParityMetaLearner.load(a.weights)
    r=evaluate(model,a.seed,a.worlds,a.v44_sample)
    Path(a.out).parent.mkdir(parents=True,exist_ok=True)
    Path(a.out).write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf-8')
    for name,m in r['categories'].items():
        print(f'{name}: neural {m["meta_correct"]}/{m["queries"]}; symbolic {m["symbolic_correct"]}/{m["queries"]}; accept {m["meta_accepted"]}/{m["queries"]}; v44 {m["v44_correct_sample"]}/{8*m["v44_sample_worlds"]}')
