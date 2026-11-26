"""Fixed held-out seeds; paired near-miss evaluation with hard-case breakdown."""
import random, json, hashlib, time
from pathlib import Path
from twm_v2.stress import near_miss_pair
from twm_v2.data import paired_worlds
from twm_v2.novel import novel_world
from twm.oracle import step as oracle_step  # EVALUATION ONLY

# Distinct from training seeds and the earlier v2.1 stress-test seed.
EVAL_SEED = 330117
SCENARIOS = [(1, 18), (3, 30), (6, 80), (12, 100), (20, 120)]


def evaluate_near_misses(model, n=50, seed=EVAL_SEED):
    ret=[]
    for k,d in SCENARIOS:
        rng=random.Random(seed + k*1009+d)
        correct=exact=pos_ok=neg_ok=0
        gap=[]
        for _ in range(n):
            pos, neg, action, tp,tn = near_miss_pair(rng,k,d)
            p,p_valid,p_prob = model.predict(pos,action)
            m,m_valid,m_prob = model.predict(neg,action)
            correct+=int(p_valid and not m_valid)
            exact+=int(p.facts==tp.facts and m.facts==tn.facts)
            pos_ok+=int(p_valid); neg_ok+=int(not m_valid)
            gap.append(p_prob-m_prob)
        ret.append(dict(conditions=k,distractors=d,pairs=n,
                        both_validity_accuracy=correct/n,both_exact_state_accuracy=exact/n,
                        positive_valid_recall=pos_ok/n,negative_reject_rate=neg_ok/n,
                        probability_gap=sum(gap)/n))
    return ret


def evaluate_special(model, n=50,seed=EVAL_SEED+404):
    """Samples outside the specific hard-negative training family."""
    rng=random.Random(seed)
    report={}
    for split in ['swap','new']:
        right=exact=0
        for i in range(n):
            pos,neg,act,tp,tn=paired_worlds(rng,split)
            a,av,_=model.predict(pos,act);b,bv,_=model.predict(neg,act)
            right+=int(av and not bv)
            exact+=int(a.facts==tp.facts and b.facts==tn.facts)
        report[f'counterfactual_{split}']={'pairs':n,'correct_pair':right/n,'exact_pair':exact/n}
    for k,d in [(0,18),(4,18),(8,45)]:
        right=exact=0
        for i in range(n):
            w,a=novel_world(rng,k=k,distractors=d,valid=bool(i%2))
            t,v=oracle_step(w,a)
            p,pv,_=model.predict(w,a)
            right+=int(v==pv);exact+=int(p.facts==t.facts)
        report[f'novel_k{k}_d{d}']={'n':n,'validity_accuracy':right/n,'exact_state':exact/n}
    return report


def compare(baseline,new,n=50,seed=EVAL_SEED):
    import torch
    torch.set_num_threads(min(2,torch.get_num_threads()))
    t0=time.time()
    with torch.no_grad():
        result={'seed':seed,'pairs_per_scenario':n,
                'scenarios':SCENARIOS,'v2_1':{'near_misses':evaluate_near_misses(baseline,n,seed),
                                              'other_tests':evaluate_special(baseline,n,seed+404)},
                'v2_2':{'near_misses':evaluate_near_misses(new,n,seed),
                                              'other_tests':evaluate_special(new,n,seed+404)}}
    result['elapsed_seconds']=round(time.time()-t0,2)
    return result
