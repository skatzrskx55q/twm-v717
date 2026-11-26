"""TWM v4.8 CPU demonstration from any current working directory.

The model is given only visible before/after, target world and action;
synthetic expected world remains in this EVALUATION-ONLY demo script.
"""
import json,random,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from twm_v48.data import graph_shift_task
from twm_v48.model import load,transition_predict


def run():
    results={}
    frozen=load(ROOT/'checkpoints/twm_v46_graph.pt',hops=18)
    old=load(ROOT/'checkpoints/twm_v46_graph.pt')
    tuned=load(ROOT/'checkpoints/twm_v48_graph.pt')
    for mode,depth in (('homogeneous',14),('hybrid',8),('ambiguous_cycle',10)):
        t=graph_shift_task(random.Random(48500+depth),mode=mode,depth=depth,
                           arity=2,effects=1,noise_edits=True)
        predictions={}
        for label,model in (('old9',old),('frozen18',frozen),('trained18',tuned)):
            out=transition_predict(model,t.demo,t.target,t.action)
            ok=bool((out.status=='predicted' and out.world.facts==t.expected.facts)
                    if t.mode=='valid' else
                    (out.status in ('abstained','unchanged') and out.world.facts==t.target.facts))
            predictions[label]={'status':out.status,'evaluation_correct':ok,
                                'number_edits':len(out.changes)}
        results[mode]={'depth':depth,'outcome_type':t.mode,'predictions':predictions}
    return results


if __name__=='__main__':
    print(json.dumps(run(),indent=2,ensure_ascii=False))
