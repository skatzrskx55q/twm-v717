"""Matched independent holdouts, with unmodified v6.1 rollout protocol."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from twm_v61.scenarios import sample
from twm_v61.evaluate import score,rollout,cf_cases,perm_cases
from twm_v61.teacher import transition
from .model import ScalarQuantitativeTransition
from .inference import predict


def load(path):
    c=torch.load(path,map_location='cpu',weights_only=True)
    m=ScalarQuantitativeTransition(c['width']);m.load_state_dict(c['state_dict']);m.eval()
    return m


def evaluate(checkpoints, out, count=300):
    torch.set_num_threads(1)
    suites={
      'in_grammar':[sample(np.random.default_rng(71001+i),4,9,1,5) for i in range(count)],
      'larger_worlds':[sample(np.random.default_rng(72001+i),12,20,1,5,rare_names=True) for i in range(count)],
      'very_large_worlds':[sample(np.random.default_rng(72501+i),24,36,1,5,rare_names=True) for i in range(count//2)],
      'untrained_amount_6':[sample(np.random.default_rng(73001+i),9,18,6,6) for i in range(count//2)]}
    all_runs={}
    for path in checkpoints:
        model=load(path)
        suites_results={k:score_using(model,v) for k,v in suites.items()}
        cf=0
        for w,a,law1,law2 in cf_cases():
            cf+=int(predict(model,w,a,law1).stocks==transition(w,a,law1)[0].stocks and
                    predict(model,w,a,law2).stocks==transition(w,a,law2)[0].stocks)
        equiv=0
        for w,a,l,w2,a2,p in perm_cases():
            pred=predict(model,w,a,l).stocks
            pred2=predict(model,w2,a2,l).stocks
            equiv+=int(tuple(pred[i] for i in p)==pred2)
        rolls=[rollout_using(model,seed=9211+j,length=60,n=12) for j in range(3)]
        all_runs[Path(path).stem]={'datasets':suites_results,
                  'counterfactual':{'pairs':150,'both_exact':cf},
                  'permutation':{'pairs':100,'equivariant':equiv},
                  'rollout':rolls}
        print(Path(path).name,{k:v['exact'] for k,v in suites_results.items()},
             'cf',cf,'rollouts',[(r['exact_steps'],r['first_error_step'],r['halted_at_step']) for r in rolls],flush=True)
    report={'training_amounts':'1-5','amount_6_unseen':True,
            'no_teacher_inference':True,'holdout_protocol':'v61_matched', 'checkpoints':all_runs}
    Path(out).parent.mkdir(parents=True,exist_ok=True)
    Path(out).write_text(json.dumps(report,indent=2,ensure_ascii=False))
    return report


def score_using(model,cases):
    counts={'worlds':0,'exact':0,'changed':0,'changed_exact':0,'refused':0,
            'refused_exact':0,'invalid_forecasts':0,'false_changes':0}
    for w,a,l in cases:
        truth,_=transition(w,a,l)
        pred=predict(model,w,a,l)
        ok=(truth.stocks==pred.stocks)
        counts['worlds']+=1;counts['exact']+=int(ok)
        changed=(w.stocks!=truth.stocks)
        counts['changed' if changed else 'refused']+=1
        counts['changed_exact' if changed else 'refused_exact']+=int(ok)
        counts['false_changes']+=int(not changed and w.stocks!=pred.stocks)
        counts['invalid_forecasts']+=int(any(s<0 or s>c for s,c in zip(pred.stocks,pred.capacities)))
    return counts


def rollout_using(model, seed=9211,length=60,n=12):
    # Copy the original v6.1 evaluation protocol, replacing only inference.
    from twm_v61.world import NumericAction,NumericLaw,OPS
    rng=np.random.default_rng(seed)
    gold,_,_=sample(rng,n,n,1,5)
    forecast=gold;exact=0;changed=0;first_error=None;invalid=0;halted_at=None
    for t in range(length):
        want_real=t%5!=0
        for trial in range(300):
            actor,src,dst=(int(z) for z in rng.choice(n,3,replace=False))
            a=NumericAction(actor,src,dst,int(rng.integers(1,6)),str(rng.choice(OPS)))
            law=NumericLaw(False,False,False)
            next_gold,_=transition(gold,a,law)
            if (next_gold.stocks!=gold.stocks)==want_real:break
        else:raise RuntimeError('Could not construct rollout')
        # If prediction is already invalid, record halt, no oracle correction.
        try: next_forecast=predict(model,forecast,a,law)
        except ValueError:
            invalid+=1;halted_at=t+1;break
        changed+=int(gold.stocks!=next_gold.stocks)
        gold=next_gold;forecast=next_forecast
        if gold.stocks==forecast.stocks:exact+=1
        elif first_error is None:first_error=t+1
        if any(s<0 or s>c for s,c in zip(forecast.stocks,forecast.capacities)):
            invalid+=1;halted_at=t+1;break
    return {'length_requested':length,'steps_run':t+1,'exact_steps':exact,
            'teacher_changed_steps_observed':changed,'first_error_step':first_error,
            'invalid_forecasts':invalid,'halted_at_step':halted_at}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoints',nargs='+',default=['checkpoints_v62/scalar_seed81.pt'])
    p.add_argument('--out',default='results_v62/heldout_scalar.json')
    a=p.parse_args();evaluate(a.checkpoints,a.out)
