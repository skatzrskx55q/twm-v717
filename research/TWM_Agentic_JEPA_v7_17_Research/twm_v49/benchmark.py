"""Independent relabelled-graph evaluation, including non-neural same-input controls."""
import argparse,json,random,time
from pathlib import Path
import torch
from torch import nn
from twm.schema import Atom
from twm_v46.model import TransitionPrediction
from .data import renamed_task
from .model import load,transition_predict,infer_correspondence,signatures,DIM
from twm_v48.model import transition_predict as matched_name_predict

CONDITIONS=(
    ('cycle_arity2','cycle',6,2),
    ('cycle_arity4','cycle',7,4),
    ('diamond_arity4','diamond',7,4),
    ('shortcuts_arity4','shortcuts',8,4),
    ('decoy_cycle','decoy_cycle',9,3),
    ('target_clutter','target_clutter',9,4),
    ('hybrid_arity4','hybrid',8,4),
    ('homogeneous_12','homogeneous',12,2),
    ('homogeneous_cycle_12','homogeneous_cycle',12,2),
    ('homogeneous_diamond','homogeneous_diamond',10,3),
    ('shared_reuse_16','shared_reuse',16,2),
    ('broken_cycle_arity4','broken_cycle',8,4),
    ('ambiguous_cycle_arity4','ambiguous_cycle',8,4),
    ('broken_cycle_14','broken_cycle',14,2),
    ('ambiguous_cycle_14','ambiguous_cycle',14,2),
)

class FixedSignatureMatcher(nn.Module):
    """No learning: exp(-L1 difference) of same observable signature vectors."""
    def forward(self,features):
        return 2.0 - 14.*features[...,:DIM].abs().mean(-1)


def success_prediction(pred,task):
    if task.mode=='valid':
        return pred.status=='predicted' and pred.world.facts==task.expected.facts
    return pred.status in ('unchanged','abstained') and pred.world.facts==task.target.facts


def oracle_upper(task,graph_net):
    """Analysis-only ceiling using HIDDEN true predicate map. Never deploy."""
    reverse={v:k for k,v in task.true_predicate_map.items()}
    clean=task.target.with_facts({
        Atom(reverse.get((a.pred,len(a.args)),(a.pred,len(a.args)))[0],a.args)
        for a in task.target.facts})
    p=matched_name_predict(graph_net,task.demo,clean,task.action)
    if p.status!='predicted':
        return TransitionPrediction(task.target.copy(),p.status,(),p.confidence,p.diagnostics)
    observed=set(task.target.facts)
    for atom,sign in p.changes:
        if sign>0:observed.add(atom)
        else:observed.discard(atom)
    return TransitionPrediction(task.target.with_facts(observed),p.status,p.changes,p.confidence,p.diagnostics)


def evaluate(seed=49071,cases=12,out=None):
    torch.set_num_threads(1)
    trained,graph=load()
    fixed=FixedSignatureMatcher()
    rng=random.Random(seed)
    result={};started=time.perf_counter()
    with torch.no_grad():
        for label,mode,depth,arity in CONDITIONS:
            correct={x:0 for x in ('learned','fixed_signature','frozen_name_only','oracle_relation_upper')}
            status={x:{} for x in correct}
            match_accuracy=0;match_recall=0;match_total=0;match_correct=0
            for _ in range(cases):
                task=renamed_task(rng,mode,depth=depth,arity=arity,effects=1)
                outputs={
                    'learned':transition_predict(trained,graph,task.demo,task.target,task.action),
                    'fixed_signature':transition_predict(fixed,graph,task.demo,task.target,task.action),
                    'frozen_name_only':matched_name_predict(graph,task.demo,task.target,task.action),
                    'oracle_relation_upper':oracle_upper(task,graph)}
                for method,p in outputs.items():
                    # The oracle branch sees a renamed *input* but exact effects
                    # and statuses are still compared with original ground truth.
                    correct[method]+=int(success_prediction(p,task))
                    status[method][p.status]=status[method].get(p.status,0)+1
                pairs=infer_correspondence(trained,task.demo.before,task.demo.action,task.target,task.action).mapping
                match_total+=len(task.true_predicate_map)
                match_correct+=sum(pairs.get(s)==v for s,v in task.true_predicate_map.items())
                match_accuracy+=len(pairs)
                match_recall+=sum(pairs.get(s)==v for s,v in task.true_predicate_map.items())
            result[label]={'mode':mode,'depth':depth,'arity':arity,'cases':cases,
                           'category':'exact_state' if mode not in ('broken_cycle','ambiguous_cycle') else 'safe_abstention',
                           'correct':correct,'statuses':status,
                           'matched_predicates':match_recall,'true_pairs':match_total,
                           'predicted_predicates':match_accuracy}
            print(label,{k:f'{v}/{cases}' for k,v in correct.items()},flush=True)
    ans={'version':'4.9','seed':seed,'cases_per_condition':cases,'conditions':result,
         'elapsed_seconds':round(time.perf_counter()-started,2),
         'evaluation_only_oracle':'True predicate mapping is used ONLY in upper-bound diagnostic; never supplied to learned or fixed-signature inference.',
         'risk':'Synthetic graphs and paired action-role anchors; output effect predicates are still shared and copied from demonstration.'}
    if out:
        p=Path(out);p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(json.dumps(ans,indent=2,ensure_ascii=False),encoding='utf-8')
    return ans

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--seed',type=int,default=49071)
    ap.add_argument('--cases',type=int,default=12)
    ap.add_argument('--out',default='experiments/v49/benchmark_a.json')
    a=ap.parse_args();evaluate(a.seed,a.cases,a.out)
