"""Independent graph-shift stress suite with an explicit non-neural baseline.

Hidden correspondences and expected states are used for SCORING ONLY.
The symbolic baseline below reads exactly the same visible task fields as
neural inference, and uses a declared, hand-crafted 'item' type filter.
"""
import argparse,json,random,time
from pathlib import Path
import numpy as np
import torch
from twm.schema import Atom
from twm_v46.model import adjacency,observed_changes
from twm_v47.model import transition_predict as predict_v47
from twm_v48.model import load,transition_predict
from .data import graph_shift_task

CONDITIONS=(
 ('cycle', 'cycle',6,3),
 ('diamond_arity4','diamond',7,4),
 ('shortcuts_arity4','shortcuts',8,4),
 ('decoy_cycle','decoy_cycle',9,3),
 ('target_clutter','target_clutter',9,4),
 ('hybrid_arity4','hybrid',8,4),
 ('homogeneous_12_arity4','homogeneous',12,4),
 ('homogeneous_16','homogeneous',16,2),
 ('homogeneous_cycle_16','homogeneous_cycle',16,2),
 ('homogeneous_diamond_16','homogeneous_diamond',16,2),
 ('shared_reuse_16','shared_reuse',16,2),
 ('broken_cycle_arity4','broken_cycle',8,4),
 ('ambiguous_cycle_arity4','ambiguous_cycle',8,4),
 ('broken_cycle_14','broken_cycle',14,2),
 ('ambiguous_cycle_14','ambiguous_cycle',14,2),
)


def symbolic_bounded_walker(demo,target,action,hops=18,typed=True):
    """Visible-facts-only Boolean relational message passing. No labels.

    Explicitly hand-designed baseline: selects only changes whose source
    arguments are all of observable entity type 'item' (synthetic prior),
    and only when each mapped source argument has a UNIQUE target witness.
    Does not read simulator hidden mapping, mode, expected world, or rules.
    """
    si_ids=tuple(sorted(demo.before.entities));ti_ids=tuple(sorted(target.entities))
    six={s:i for i,s in enumerate(si_ids)};tix={s:i for i,s in enumerate(ti_ids)}
    sa=adjacency(demo.before,si_ids,'cpu');ta=adjacency(target,ti_ids,'cpu')
    pairs=[(sa[key].numpy().astype(np.int16),ta[key].numpy().astype(np.int16))
           for key in sorted(sa.keys()&ta.keys())]
    state=np.zeros((len(si_ids),len(ti_ids)),dtype=np.bool_)
    for x,y in zip(demo.action.args,action.args):state[six[x],tix[y]]=True
    witnesses=state.copy()
    for _ in range(hops):
        new=np.zeros_like(state)
        for a,b in pairs:
            new |= (a @ state.astype(np.int16) @ b.T) > 0
        witnesses |= new
        state=new
    world=set(target.facts);all_changes=[];unknown=False
    for atom,sign in observed_changes(demo):
        if typed and any(demo.before.entities[a]!='item' for a in atom.args):
            continue
        dst_args=[]
        for src in atom.args:
            choices=[key for col,key in enumerate(ti_ids) if witnesses[six[src],col] and
                     demo.before.entities[src]==target.entities[key]]
            if len(choices)!=1:
                unknown=True;break
            dst_args.append(choices[0])
        if len(dst_args)!=len(atom.args):continue
        selected=Atom(atom.pred,tuple(dst_args))
        if sign>0:world.add(selected)
        else:world.discard(selected)
        all_changes.append((selected,sign))
    # If we found a transferable effect, partial ambiguity is never allowed.
    if unknown and all_changes:return ('abstained',target.facts)
    if not all_changes:return ('unchanged',target.facts)
    return ('predicted',frozenset(world))


def success(p,task):
    if task.mode=='valid':
        return p.status=='predicted' and p.world.facts==task.expected.facts
    return p.status in ('unchanged','abstained') and p.world.facts==task.target.facts


def benchmark(seed=48071,cases=15,
              old='checkpoints/twm_v46_graph.pt',
              trained='checkpoints/twm_v48_graph.pt',out=None):
    torch.set_num_threads(1)
    pretrained=load(old)
    deeper=load(old,hops=18)
    tuned=load(trained)
    rng=random.Random(seed)
    tic=time.perf_counter()
    result={}
    with torch.no_grad():
        for label,mode,depth,arity in CONDITIONS:
            total={k:0 for k in ('pretrained_9','frozen_18','tuned_18','symbolic_18')}
            statuses={k:{} for k in total}
            for _ in range(cases):
                task=graph_shift_task(rng,mode,depth=depth,arity=arity,
                                      distractors=4,noise_edits=True,effects=1)
                for key,model in (('pretrained_9',pretrained),('frozen_18',deeper),('tuned_18',tuned)):
                    p=transition_predict(model,task.demo,task.target,task.action)
                    total[key]+=int(success(p,task))
                    statuses[key][p.status]=statuses[key].get(p.status,0)+1
                st,final=symbolic_bounded_walker(task.demo,task.target,task.action,hops=18,typed=True)
                good=st=='predicted' and final==task.expected.facts if task.mode=='valid' \
                     else st in ('unchanged','abstained') and final==task.target.facts
                total['symbolic_18']+=int(good)
                statuses['symbolic_18'][st]=statuses['symbolic_18'].get(st,0)+1
            result[label]={'mode':mode,'depth':depth,'arity':arity,
                           'kind':'exact_state' if mode not in ('broken_cycle','ambiguous_cycle') else 'safe_refusal',
                           'cases':cases,'correct':total,'statuses':statuses}
    ans={'version':'v4.8','seed':seed,'per_condition':cases,
         'weights_old':str(old),'weights_new':str(trained),
         'test_conditions':result,
         'elapsed_seconds':round(time.perf_counter()-tic,3),
         'benchmark_contract':'exact full state AND status predicted for valid; unchanged/abstained with untouched world for negatives',
         'symbolic_prior':'Hand-crafted item type prior removes known auxiliary-type noise; no hidden simulation truth',
         'warning':'Training/evaluation synthetic family; effects and relation signatures copied from observed demonstration; not universal law induction'}
    if out:
        dest=Path(out);dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_text(json.dumps(ans,ensure_ascii=False,indent=2),encoding='utf-8')
    return ans

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,default=48071)
    ap.add_argument('--cases',type=int,default=15)
    ap.add_argument('--out',default='experiments/v48/benchmark_a.json')
    a=ap.parse_args()
    r=benchmark(seed=a.seed,cases=a.cases,out=a.out)
    for k,v in r['test_conditions'].items():
        print(f"{k:28s} "+' '.join(f"{n}={x}/{v['cases']}" for n,x in v['correct'].items()),flush=True)
