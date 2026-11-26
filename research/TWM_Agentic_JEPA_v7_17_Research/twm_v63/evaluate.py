"""Independent audit with reserved random seeds, strict full-state scoring.

The gold oracle is imported only by evaluation, never by inference/model.
"""
import argparse,json
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch
from twm_v61.scenarios import sample
from twm_v61.world import NumericAction,NumericLaw,OPS,permute
from .world import JointLaw,REL_MODES,PREDICATES
from .teacher import reference_next
from .inference import predict
from .train import make_cases
from .model import JointTransition


def load(path):
    obj=torch.load(path,map_location='cpu',weights_only=True)
    model=JointTransition(obj['width']);model.load_state_dict(obj['state_dict']);model.eval()
    return model


def exact_world(a,b):
    return a.stocks==b.stocks and all(getattr(a,k)==getattr(b,k) for k in PREDICATES)


def score(model,cases):
    r=dict(total=0,full_exact=0,numeric_exact=0,relation_exact=0,
           positive_relation_worlds=0,positive_relation_full_exact=0,
           relation_false_changes=0,numeric_invalid=0,relation_false_positive=0)
    for w,a,l,t,e in cases:
        p=predict(model,w,a,l);r['total']+=1
        nk=p.stocks==t.stocks;rk=all(getattr(p,k)==getattr(t,k) for k in PREDICATES)
        r['full_exact']+=int(nk and rk);r['numeric_exact']+=int(nk);r['relation_exact']+=int(rk)
        changed=any(getattr(w,k)!=getattr(t,k) for k in PREDICATES)
        r['positive_relation_worlds']+=int(changed)
        r['positive_relation_full_exact']+=int(changed and nk and rk)
        r['relation_false_changes']+=int(not changed and any(getattr(w,k)!=getattr(p,k) for k in PREDICATES))
        r['relation_false_positive']+=int(any((getattr(p,k)-getattr(w,k))-(getattr(t,k)-getattr(w,k)) for k in PREDICATES))
        r['numeric_invalid']+=int(any(v<0 or v>c for v,c in zip(p.stocks,p.capacities)))
    return r


def rollout(model,seed=660001,length=45):
    rng=np.random.default_rng(seed)
    w,_,_=sample(rng,9,9,1,5)
    oracle=w;forecast=w;exact=0;first=None;halt=None;changed=0
    for step in range(length):
        want=step%4!=0
        for _ in range(160):
            actor,src,dst=(int(q) for q in rng.choice(len(w.stocks),3,replace=False))
            act=NumericAction(actor,src,dst,int(rng.integers(1,6)),str(rng.choice(OPS)))
            mode=str(rng.choice(REL_MODES[1:]))
            law=JointLaw(NumericLaw(bool(rng.random()<0.25),False,False),mode)
            gold,_=reference_next(oracle,act,law)
            if (not exact_world(oracle,gold))==want:break
        changed+=int(not exact_world(oracle,gold))
        try: pred=predict(model,forecast,act,law)
        except ValueError:
            halt=step+1;break
        oracle=gold;forecast=pred
        if exact_world(oracle,forecast):exact+=1
        elif first is None:first=step+1
        if any(v<0 or v>c for v,c in zip(forecast.stocks,forecast.capacities)):
            halt=step+1;break
    return {'seed':seed,'requested':length,'steps_run':step+1,'exact_steps':exact,
            'first_incorrect_step':first,'halted_at_step':halt,'changed_actions':changed}


def counterfactual(model,count=60):
    rng=np.random.default_rng(650001);both=0;changed=0;differences=0
    for i in range(count):
        w,a,nlaw=sample(rng,5,11,1,5,desired=True)
        l1=JointLaw(nlaw,'none');l2=JointLaw(nlaw,str(REL_MODES[1+i%3]))
        t1,_=reference_next(w,a,l1);t2,_=reference_next(w,a,l2)
        p1=predict(model,w,a,l1);p2=predict(model,w,a,l2)
        both+=int(exact_world(p1,t1) and exact_world(p2,t2))
        changed+=int(not exact_world(t1,t2))
        differences+=int(exact_world(p1,p2)==exact_world(t1,t2))
    return {'pairs':count,'both_exact':both,'gold_rule_changed_result_pairs':changed,
            'correct_same_vs_different_decision':differences}


def permutations(model,count=40):
    rng=np.random.default_rng(670001);success=0
    cases=make_cases(640001,count,4,13)
    for w,a,l,t,event in cases:
        p=rng.permutation(len(w.stocks)).tolist()
        w2,a2=permute(w,a,p)
        f1=predict(model,w,a,l);f2=predict(model,w2,a2,l)
        # World permutation updates directed edge endpoints consistently.
        q,ignored=permute(f1,a,p)
        success+=int(exact_world(q,f2))
    return {'cases':count,'equivariant':success}


def evaluate(paths,out='results_v63/heldout_audit.json'):
    torch.set_num_threads(1)
    suites={
      'ordinary':make_cases(630001,120,4,10,1,5),
      'larger':make_cases(630111,70,15,22,1,5),
      'amount_6_untrained':make_cases(630221,70,6,12,6,6),
      'mixed_modes':make_cases(630331,120,8,13,1,5)}
    results={}
    for path in paths:
        m=load(path)
        result={'datasets':{name:score(m,cases) for name,cases in suites.items()},
                'counterfactual':counterfactual(m),
                'permutation':permutations(m),
                'rollouts':[rollout(m,seed=660001+i, length=45) for i in range(3)]}
        results[Path(path).stem]=result
        print(Path(path).stem,[(k,d['full_exact'],d['total'],d['positive_relation_full_exact'],d['positive_relation_worlds'])
              for k,d in result['datasets'].items()], 'cf',result['counterfactual']['both_exact'],
              'rolls',[(r['exact_steps'],r['halted_at_step']) for r in result['rollouts']],flush=True)
    output={'methods':'No teacher import in runtime. Oracle read only in evaluator/trainer.',
            'train_amounts':[1,5],'unseen_amount_6':True,
            'exact_state_requires_numeric_and_all_three_relation_sets':True,
            'audit_seeds':[630001,630111,630221,630331,650001,660001,670001],
            'models':results}
    Path(out).parent.mkdir(exist_ok=True,parents=True)
    Path(out).write_text(json.dumps(output,ensure_ascii=False,indent=2))
    return output

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--checkpoints',nargs='+',default=[
        'checkpoints_v63/joint_seed91.pt','checkpoints_v63/joint_seed92.pt']);ap.add_argument('--out',default='results_v63/heldout_audit.json')
    args=ap.parse_args();evaluate(args.checkpoints,args.out)
