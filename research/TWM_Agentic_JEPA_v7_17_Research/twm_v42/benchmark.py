"""Independent in-family and shifted-law selective prediction benchmark.

Reports accuracy, selective risk, abstention and set coverage SEPARATELY.
No calibration/test reuse; separate fixed seeds. A set-coverage guarantee
requires exchangeability with calibration and is NOT claimed on OOD tests.
"""
import argparse,json,math
from itertools import product
from pathlib import Path
import torch
import numpy as np
from twm_v41.train import load as load_base
from .data import episodes,stack
from .uncertainty import predictor_features,reliable_probability,self_consistency_score
from .train import load as load_head,load_guard,load_simple_guard
from .baselines import nearest_neighbor_loo_error


def novel_law_episodes(seed,num_cases,n,k,kind,noise=.02):
    """Held-out causal truth functions, used ONLY by evaluation generator."""
    rng=np.random.default_rng(seed)
    all_x=np.array(tuple(product((0,1),repeat=n)),dtype=np.float32)
    out=[]
    for _ in range(num_cases):
        indices=rng.permutation(len(all_x))
        observe=all_x[indices[:k]]
        query=all_x[indices[k]]
        chosen=rng.choice(n,size=(4 if kind=='parity4' else 3),replace=False)
        def outcome(row):
            count=int(row[chosen].sum())
            return (count%2) if kind=='parity4' else int(count>=2)
        yy=np.array([outcome(x) for x in observe],dtype=np.float32)
        if noise:
            corrupt=rng.random(k)<noise
            yy=np.where(corrupt,1-yy,yy)
        target=outcome(query)
        X=np.zeros((k,8),dtype=np.float32)
        Q=np.zeros(8,dtype=np.float32)
        X[:,:n]=observe*2-1
        Q[:n]=query*2-1
        out.append((X,yy*2-1,Q,n,target,tuple(map(tuple,observe)),tuple(query),kind))
    return out

def score_stats(prob,truth,conformal):
    pred=(prob>=.5)
    correct=(pred==(truth>=.5))
    confidence=torch.maximum(prob,1-prob)
    selected=[];set_cover=[];wrong_high=[]
    for p,yy in zip(prob.tolist(),truth.tolist()):
        s=conformal.classes(p)
        selected.append(len(s)==1)
        set_cover.append(int(yy) in s)
        wrong_high.append((max(p,1-p)>=.8) and ((p>=.5)!=bool(yy)))
    accept=torch.tensor(selected,dtype=torch.bool)
    return {'n':len(pred),'point_correct':int(correct.sum()),
            'point_accuracy':round(float(correct.float().mean()),4),
            'coverage_fraction':round(float(accept.float().mean()),4),
            'accepted':int(accept.sum()),
            'accepted_correct':int((correct&accept).sum()),
            'accepted_errors':int(((~correct)&accept).sum()),
            'accepted_accuracy':round(float(correct[accept].float().mean()),4) if bool(accept.any()) else None,
            'prediction_set_coverage':round(sum(set_cover)/len(set_cover),4),
            'wrong_high_confidence_ge_0_8':sum(wrong_high),
            'mean_confidence':round(float(confidence.mean()),4)}


def evaluate_set(base,head,con,rawcon,guard,simple_guard,*,seed,n_cases,n_range,support_range,kind='train',noise=.02):
    sample=(novel_law_episodes(seed,n_cases,n_range[0],support_range[0],kind,noise=noise)
            if kind in ('parity4','majority3') else
            episodes(seed,n_cases,n_range=n_range,support_range=support_range,kind=kind,noise=noise))
    probs=[];raws=[];targets=[];scores=[];simples=[]
    for i in range(0,len(sample),96):
        X,y,m,q,n,t=stack(sample[i:i+96])
        with torch.no_grad():
            logits,var,_=base(X,y,m,q,n)
            pr=reliable_probability(logits,head(predictor_features(X,y,m,q,n,logits,var)))
        scores.append(self_consistency_score(base,X,y,m,n))
        simples.append(nearest_neighbor_loo_error(X,y,m,n))
        probs.append(pr);raws.append(logits.sigmoid());targets.append(t)
    prob=torch.cat(probs);raw=torch.cat(raws);truth=torch.cat(targets)
    sc=torch.cat(scores);passes=sc<=guard.threshold
    simple_scores=torch.cat(simples);simple_passes=simple_scores<=simple_guard.threshold
    guarded=score_stats(prob,truth,con)
    pred=(prob>=.5);good=pred==(truth>.5)
    # The guard can reject additional examples, never force a decision.
    accepted_by_con=torch.tensor([len(con.classes(float(p)))==1 for p in prob])
    selected=accepted_by_con & passes
    simple_selected=accepted_by_con & simple_passes
    guarded.update({'accepted':int(selected.sum()),'accepted_correct':int((selected&good).sum()),
                    'accepted_errors':int((selected&~good).sum()),
                    'accepted_accuracy':round(float(good[selected].float().mean()),4) if bool(selected.any()) else None,
                    'coverage_fraction':round(float(selected.float().mean()),4),
                    'model_mismatch_rejected':int((~passes).sum()),
                    'mean_observed_experience_loss':round(float(sc.mean()),4),
                    'set_coverage_after_guard':round(float((torch.tensor([int(y) in (con.classes(float(p)) if ok else (0,1)) for p,y,ok in zip(prob,truth,passes)])).float().mean()),4)})

    simple_control={'threshold':simple_guard.threshold,'accepted':int(simple_selected.sum()),
       'accepted_errors':int((simple_selected&~good).sum()),
       'accepted_correct':int((simple_selected&good).sum()),
       'model_mismatch_rejected':int((~simple_passes).sum()),
       'mean_neighbor_error':round(float(simple_scores.mean()),4)}
    return {'case_generation_seed':seed,'law_family':kind,'n_conditions_range':n_range,
            'n_obs_range':support_range,'noise_probability':noise,'unseen_queries_only':True,
            'learned_risk':score_stats(prob,truth,con),
            'experience_guarded_risk':guarded,
            'simple_nearest_neighbor_guard_control':simple_control,
            'original_v41_confidence':score_stats(raw,truth,rawcon)}


def run(ckpt='checkpoints/twm_v42_reliability.pt',base_ckpt='checkpoints/twm_v41_compositional.pt',cases=400):
    torch.set_num_threads(1)
    base=load_base(base_ckpt)
    head,con,rawcon=load_head(ckpt)
    guard=load_guard(ckpt)
    simple_guard=load_simple_guard(ckpt)
    tests={
        # Exactly same generative distribution as split-conformal calibration.
        'in_distribution':dict(seed=42901,n_cases=cases,n_range=(3,5),support_range=(6,18),kind='train',noise=.02),
        'size_shift_6_factors':dict(seed=42902,n_cases=cases,n_range=(6,6),support_range=(14,14),kind='train',noise=.02),
        'novel_xor3_xnor3':dict(seed=42903,n_cases=cases,n_range=(6,6),support_range=(14,14),kind='ood',noise=.02),
        'novel_xor3_xnor3_more_evidence':dict(seed=42904,n_cases=cases,n_range=(7,7),support_range=(28,28),kind='ood',noise=.02),
        'more_noise_id_laws':dict(seed=42905,n_cases=cases,n_range=(3,5),support_range=(6,18),kind='train',noise=.12),
        'novel_parity_4_factors':dict(seed=42906,n_cases=cases,n_range=(6,6),support_range=(14,14),kind='parity4',noise=.02),
        'novel_majority_3_factors':dict(seed=42907,n_cases=cases,n_range=(6,6),support_range=(14,14),kind='majority3',noise=.02),
    }
    outputs={k:evaluate_set(base,head,con,rawcon,guard,simple_guard,**args) for k,args in tests.items()}
    return {'experiment':'TWM v4.2 learned reliability + split conformal',
            'calibration_split_n':con.n_cal,'target_marginal_set_coverage_ID':1-con.alpha,
            'experience_guard_ID_threshold':guard.threshold,
            'simple_baseline_ID_threshold':simple_guard.threshold,
            'experience_guard_calibration_worlds':guard.calibration_size,
            'conformal_qhat_learned':con.qhat,'conformal_qhat_original':rawcon.qhat,
            'crucial_limit':'coverage guarantee is marginal and requires exchangeability; it does not transfer to shifted law families',
            'shift_warnings':'No absolute OOD detection guarantee; both confidence and reliability models may be confidently wrong on unseen law types.',
            'experiments':outputs}

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--cases',type=int,default=400);a.add_argument('--out',default='experiments/v42/evaluation.json')
    v=a.parse_args();r=run(cases=v.cases)
    dst=Path(v.out);dst.parent.mkdir(parents=True,exist_ok=True)
    dst.write_text(json.dumps(r,indent=2,ensure_ascii=False))
    print(json.dumps(r,indent=2,ensure_ascii=False))
