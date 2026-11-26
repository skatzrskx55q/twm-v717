"""Diagnostic error decomposition. Oracle imports only for this evaluation."""
import argparse,json
from pathlib import Path
import torch
from twm_v63.train import make_cases
from twm_v63.evaluate import load,exact_world
from twm_v63.inference import predict
from twm_v61.world import read_features
from twm_v63.world import PREDICATES


def diagnose(paths,out='results_v65/error_diagnostics.json'):
    torch.set_num_threads(1)
    cases=make_cases(870017,500,5,12)
    result={'worlds':500,'seed':870017,'purpose':'development diagnosis used BEFORE v6.5 training',
            'models':{}}
    for path in paths:
        model=load(path)
        r=dict(exact=0,gate_false_accept=0,gate_false_reject=0,
               numeric_errors=0,relation_errors=0,numeric_invalid=0)
        for w,a,l,t,accepted in cases:
            slot=torch.from_numpy(read_features(w,a,l.numeric))
            with torch.no_grad():gate=int(model.event_logits(slot[a.actor:a.actor+1]).argmax(-1).item())
            p=predict(model,w,a,l)
            r['exact']+=int(exact_world(p,t))
            r['gate_false_accept']+=int(gate and not accepted)
            r['gate_false_reject']+=int(not gate and accepted)
            r['numeric_errors']+=int(p.stocks!=t.stocks)
            r['relation_errors']+=int(any(getattr(p,k)!=getattr(t,k) for k in PREDICATES))
            r['numeric_invalid']+=int(any(s<0 or s>c for s,c in zip(p.stocks,p.capacities)))
        result['models'][Path(path).stem]=r
        print(Path(path).stem,r,flush=True)
    Path(out).parent.mkdir(parents=True,exist_ok=True)
    Path(out).write_text(json.dumps(result,ensure_ascii=False,indent=2))
    return result

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('paths',nargs='+');p=a.parse_args()
    diagnose(p.paths)
