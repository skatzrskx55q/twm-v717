"""Fresh counterfactual and renumbering tests; oracle ONLY used in evaluation."""
from pathlib import Path
import json
import numpy as np
from twm_v61.scenarios import sample
from twm_v61.world import permute
from twm_v63.world import JointLaw,REL_MODES
from twm_v63.teacher import reference_next
from twm_v63.evaluate import load,exact_world
from twm_v63.inference import predict
from twm_v63.train import make_cases


def run(paths,out='results_v64/diagnostics.json'):
    model_results={}
    for path in paths:
        model=load(path)
        rng=np.random.default_rng(780001)
        pairs=80; correct=0; discriminating=0; counterfactual_response=0
        for i in range(pairs):
            w,a,nlaw=sample(rng,5,12,1,5,desired=True)
            l1=JointLaw(nlaw,'none')
            l2=JointLaw(nlaw,REL_MODES[1+i%3])
            t1,_=reference_next(w,a,l1)
            t2,_=reference_next(w,a,l2)
            p1=predict(model,w,a,l1)
            p2=predict(model,w,a,l2)
            correct+=int(exact_world(p1,t1) and exact_world(p2,t2))
            discriminating+=int(not exact_world(t1,t2))
            counterfactual_response+=int(exact_world(p1,p2)==exact_world(t1,t2))
        rng=np.random.default_rng(780501)
        equiv=0
        for w,a,l,t,e in make_cases(780601,50,5,13):
            order=rng.permutation(len(w.stocks)).tolist()
            w2,a2=permute(w,a,order)
            p1=predict(model,w,a,l)
            p2=predict(model,w2,a2,l)
            expect,_=permute(p1,a,order)
            equiv+=int(exact_world(expect,p2))
        model_results[Path(path).stem]={'counterfactual_pairs':pairs,
          'both_exact':correct,'discriminating_gold_pairs':discriminating,
          'same_or_different_correct':counterfactual_response,
          'permutation_equivariant':equiv,'permutation_cases':50}
        print('DIAG',Path(path).stem,model_results[Path(path).stem],flush=True)
    data={'seeds':[780001,780501,780601], 'models':model_results}
    Path(out).parent.mkdir(parents=True,exist_ok=True)
    Path(out).write_text(json.dumps(data,indent=2,ensure_ascii=False))
    return data
if __name__=='__main__':
    import sys
    run(sys.argv[1:])
