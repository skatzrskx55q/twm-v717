"""Independent synthetic cross-world benchmark; ONLY this reads task.truth."""
import argparse,json,random,time
from pathlib import Path
import torch
from .data import make_transfer
from .model import load
from .baselines import predict as symbolic_predict


def run(n=10,seed=39001,depths=(2,4,7),families=('binary',),
        modes=((True,False,False),(True,True,False),(True,False,True),(True,True,True)),
        source_budget=8, source_noise=0.,
        distractors=2,margin=.1):
    torch.set_num_threads(1)
    rng=random.Random(seed)
    pred=load(pointer_margin=margin)
    rows=[];begin=time.perf_counter()
    for family in families:
        for depth in depths:
            exact=0;complete=0;conditional=0;right_endpoint=0;abstain=0
            total=0;causal_only=0;graph_only=0;symbolic_exact=0;times=[]
            for j in range(n):
                s=rng.randrange(10_000_000,2_000_000_000)
                mode=(True,True,True) if family in ('broken','tied','reversed') else modes[j%len(modes)]
                task=make_transfer(s,hops=depth,effects=3,distractors=distractors,
                                   family=family,mode=mode,noise=source_noise)
                observations=task.observations
                if source_budget<8:
                    # Maintain extreme modes but deliberately remove some
                    # distinguishing interventions. Same subset for baselines.
                    keep=[0,7]+rng.sample(list(range(1,7)),max(0,source_budget-2))
                    observations=tuple(observations[i] for i in sorted(keep))
                t=time.perf_counter()
                out=pred.predict(observations,task.target,task.action,task.contexts)
                base=symbolic_predict(observations,task.target,task.action,task.contexts)
                times.append(time.perf_counter()-t)
                total+=1
                complete+=(out.status=='complete')
                abstain+=(out.status!='complete')
                # 'broken' and 'tied' are insufficiently identified and only
                # rejection is scored (not a guessed next-state oracle).
                if family in ('broken','tied','reversed'):
                    exact+=(out.status=='partial_abstention')
                    symbolic_exact+=(base.status=='partial_abstention')
                else:
                    good=out.world.facts==task.truth.facts
                    exact+=good and out.status=='complete'
                    conditional+=good
                    symbolic_exact+=(base.status=='complete' and base.world.facts==task.truth.facts)
                    causal_only+=pred.predict(observations,task.target,task.action,
                            task.contexts,disable_graph=True).world.facts==task.truth.facts
                    graph_only+=pred.predict(observations,task.target,task.action,
                            task.contexts,disable_causal=True).world.facts==task.truth.facts
            rows.append({'family':family,'hops':depth,'n':total,'exact_complete':int(exact),
                         'state_match_including_partial':int(conditional),
                         'complete':int(complete),'abstained':int(abstain),
                         'causal_only_exact':int(causal_only),'graph_only_exact':int(graph_only),
                         'symbolic_exact_or_correct_abstain':int(symbolic_exact),
                         'mean_sec':round(sum(times)/len(times),4)})
    return {'seed':seed,'n_per_family_depth':n,'source_probes':source_budget,'source_noise':source_noise,
            'modes_evaluated':[list(x) for x in modes],
            'threshold':margin,'rows':rows,'elapsed_s':round(time.perf_counter()-begin,2),
            'note':'No target ground truth is accessible to inference; source mechanism class has 17 fixed hypotheses.'}


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--n',type=int,default=10)
    parser.add_argument('--seed',type=int,default=39001)
    parser.add_argument('--depths',type=int,nargs='+',default=[2,4,7])
    parser.add_argument('--families',nargs='+',default=['binary'])
    parser.add_argument('--margin',type=float,default=.1)
    parser.add_argument('--source-budget',type=int,choices=[2,3,4,5,6,7,8],default=8)
    parser.add_argument('--source-noise',type=float,default=0.)
    parser.add_argument('--out',default='results_v39/benchmark.json')
    a=parser.parse_args()
    report=run(a.n,a.seed,tuple(a.depths),tuple(a.families),margin=a.margin,source_budget=a.source_budget,source_noise=a.source_noise)
    Path(a.out).parent.mkdir(exist_ok=True,parents=True)
    Path(a.out).write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps(report,ensure_ascii=False,indent=2))
