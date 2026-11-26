"""Independent held-out tests, real autonomous rollouts and negative OOD.
No oracle is called by the inference path. The teacher is used only to score it.
"""
import argparse, json
from pathlib import Path
from dataclasses import replace
import numpy as np
import torch
from .model import QuantitativeTransition,GatedQuantitativeTransition
from .inference import predict,is_physically_valid
from .teacher import transition
from .scenarios import sample
from .world import NumericWorld,NumericAction,NumericLaw,permute,OPS


def load(path):
    c=torch.load(path,map_location='cpu',weights_only=True)
    model_cls=GatedQuantitativeTransition if c.get('gated',False) else QuantitativeTransition
    m=model_cls(c['width']);m.load_state_dict(c['state_dict']);m.eval()
    return m


def score(model,cases):
    counts={'worlds':0,'exact':0,'changed':0,'changed_exact':0,'refused':0,
            'refused_exact':0,'false_changes':0,'unchanged_fields':0,
            'unchanged_fields_correct':0,'invalid_forecasts':0}
    for world,action,law in cases:
        truth,_=transition(world,action,law)
        pred=predict(model,world,action,law)
        counts['worlds']+=1
        ok=(truth.stocks==pred.stocks)
        counts['exact']+=int(ok)
        counts['invalid_forecasts']+=int(not is_physically_valid(pred))
        if truth.stocks!=world.stocks:
            counts['changed']+=1;counts['changed_exact']+=int(ok)
        else:
            counts['refused']+=1;counts['refused_exact']+=int(ok)
            counts['false_changes']+=int(pred.stocks!=world.stocks)
        for i in range(len(world.stocks)):
            if world.stocks[i]==truth.stocks[i]:
                counts['unchanged_fields']+=1
                counts['unchanged_fields_correct']+=int(pred.stocks[i]==world.stocks[i])
    return counts


def cf_cases(seed=85211,count=150):
    rng=np.random.default_rng(seed)
    result=[]
    for i in range(count):
        w,a,_=sample(rng,4,12,1,5,desired=True)
        w=replace(w,owns=frozenset(e for e in w.owns if e!=(a.actor,a.source)))
        law_yes=NumericLaw(False,False,False)
        law_no=NumericLaw(True,False,False)
        yes,status_yes=transition(w,a,law_yes)
        no,status_no=transition(w,a,law_no)
        assert status_yes and not status_no and yes.stocks!=no.stocks
        result.append((w,a,law_yes,law_no))
    return result


def perm_cases(seed=85217,count=100):
    rng=np.random.default_rng(seed)
    out=[]
    for i in range(count):
        w,a,l=sample(rng,7,20,1,5,rare_names=True)
        p=tuple(int(j) for j in rng.permutation(len(w.stocks)))
        w2,a2=permute(w,a,p)
        out.append((w,a,l,w2,a2,p))
    return out


def rollout(model, seed=9211, length=60, n=12):
    rng=np.random.default_rng(seed)
    initial,_,_=sample(rng,n,n,1,5)
    gold=initial;forecast=initial
    exact=0;changed=0;first_error=None; invalid=0;halted_at=None
    for t in range(length):
        # Build the future ACTION schedule independently of the neural state.
        # To test both genuine transitions and failures, select feasible actions
        # using the oracle only for EVALUATION CASE GENERATION.
        chosen=None
        want_real=(t%5!=0)
        for _ in range(300):
            actor,src,dst=(int(z) for z in rng.choice(n,3,replace=False))
            a=NumericAction(actor,src,dst,int(rng.integers(1,6)),str(rng.choice(OPS)))
            law=NumericLaw(False,False,False)
            next_gold,_=transition(gold,a,law)
            if (next_gold.stocks!=gold.stocks)==want_real:
                chosen=(a,law,next_gold);break
        if chosen is None:
            raise RuntimeError('Could not construct required rollout transition')
        a,law,next_gold=chosen
        next_forecast=predict(model,forecast,a,law)
        changed+=int(gold.stocks!=next_gold.stocks)
        gold=next_gold;forecast=next_forecast
        if gold.stocks==forecast.stocks:exact+=1
        elif first_error is None:first_error=t+1
        if not is_physically_valid(forecast):
            invalid+=1;halted_at=t+1;break
    return {'length_requested':length,'steps_run':t+1,'exact_steps':exact,
            'teacher_changed_steps_observed':changed,'first_error_step':first_error,
            'invalid_forecasts':invalid,'halted_at_step':halted_at}


def evaluate(checkpoints, out, count=300):
    torch.set_num_threads(1)
    sets={
       'in_grammar':[(sample(np.random.default_rng(71001+i),4,9,1,5)) for i in range(count)],
       'larger_worlds':[(sample(np.random.default_rng(72001+i),12,20,1,5,rare_names=True)) for i in range(count)],
       'very_large_worlds':[(sample(np.random.default_rng(72501+i),24,36,1,5,rare_names=True)) for i in range(count//2)],
       'untrained_amount_6':[(sample(np.random.default_rng(73001+i),9,18,6,6)) for i in range(count//2)],
    }
    cfs=cf_cases();perms=perm_cases()
    all_results={}
    for path in checkpoints:
        model=load(path)
        r={'checkpoint':str(path),'datasets':{name:score(model,cases) for name,cases in sets.items()}}
        good=0;positive_changes=0
        for w,a,l1,l2 in cfs:
            p1=predict(model,w,a,l1);p2=predict(model,w,a,l2)
            y1,_=transition(w,a,l1);y2,_=transition(w,a,l2)
            good+=int(p1.stocks==y1.stocks and p2.stocks==y2.stocks)
            positive_changes+=int(p1.stocks!=p2.stocks)
        r['counterfactual']={'pairs':len(cfs),'both_exact':good,'neural_predictions_differ':positive_changes}
        equiv=0;correct_both=0
        for w,a,l,w2,a2,p in perms:
            pred1=predict(model,w,a,l).stocks
            pred2=predict(model,w2,a2,l).stocks
            equiv+=int(tuple(pred1[i] for i in p)==pred2)
            y,_=transition(w,a,l)
            correct_both+=int(pred1==y.stocks and pred2==tuple(y.stocks[i] for i in p))
        r['permutation']={'pairs':len(perms),'equivariant':equiv,'correct_both':correct_both}
        r['rollout']=[rollout(model,seed=9211+j,length=60,n=12) for j in range(3)]
        all_results[Path(path).stem]=r
        print(Path(path).stem,json.dumps({k: v if k!='datasets' else {a:b['exact'] for a,b in v.items()} for k,v in r.items() if k!='checkpoint'},ensure_ascii=False),flush=True)
    Path(out).parent.mkdir(parents=True,exist_ok=True)
    Path(out).write_text(json.dumps({'protocol':'v61_holdout_2026-10-24',
          'inference_teacher_free':True, 'train_amounts':'1-5', 'teacher_for_scoring_only':True,
          'checkpoints':all_results},ensure_ascii=False,indent=2),encoding='utf8')
    return all_results

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='results_v61/heldout_audit.json')
    p.add_argument('--checkpoints',nargs='+',default=[f'checkpoints_v61/quant_seed{s}.pt' for s in (61,62,63)])
    p.add_argument('--count',type=int,default=300)
    a=p.parse_args();evaluate(a.checkpoints,a.out,a.count)
