"""Disjoint-seed/cross-vocabulary evaluation; no oracle used by the model."""
import argparse, json, random
from pathlib import Path
import torch
from twm.schema import Atom
from .data import episode, indirect_episode
from .baselines import noop, deterministic_role_copy
from .train import load


def evaluate(model,seed=837100,n=200):
    rng=random.Random(seed)
    modes=[('seen_shape',2,2,2,1),('new_roles',4,3,3,3),
           ('heavy_noise',4,3,3,8),('no_noise',3,4,4,0)]
    result=[]
    for label,arity,adds,rems,noise in modes:
        for status in (True,False):
            count=0; valid_ok=0; exact=0; tp=fp=fn=0; unique_preds=set()
            exact_noop=exact_copy=0
            for i in range(n):
                task=episode(rng,split='heldout',arity=arity,add_count=adds,remove_count=rems,
                             noise_count=noise,valid=status)
                unique_preds.update(a.pred for a in task.demonstration.after.facts^
                                    task.demonstration.before.facts)
                pred,ok,_=model.predict(task.demonstration,task.target,task.action)
                valid_ok+=int(ok==task.valid)
                exact+=int(pred.facts==task.truth.facts)
                exact_noop+=int(noop(task).facts==task.truth.facts)
                exact_copy+=int(deterministic_role_copy(task).facts==task.truth.facts)
                true_delta=task.truth.facts^task.target.facts
                pred_delta=pred.facts^task.target.facts
                tp+=len(true_delta&pred_delta);fp+=len(pred_delta-true_delta);fn+=len(true_delta-pred_delta)
                count+=1
            result.append({'group':label,'valid':status,'n':count,'arity':arity,
                           'causal_add':adds,'causal_remove':rems,'incidental_edits':noise,
                           'distinct_observed_predicates':len(unique_preds),
                           'validity_accuracy':valid_ok/count,
                           'exact_state_accuracy':exact/count,
                           'noop_exact':exact_noop/count,
                           'oracle_gated_role_copy_exact':exact_copy/count,
                           'edit_precision':tp/max(tp+fp,1),
                           'edit_recall':tp/max(tp+fn,1)})
    # An explicit hard OOD family with relation-linked objects beyond action args.
    indirect_ok=0;indirect_count=n
    for _ in range(indirect_count):
        task=indirect_episode(rng)
        pred,_,_=model.predict(task.demonstration,task.target,task.action)
        indirect_ok+=int(pred.facts==task.truth.facts)
    return {'seed':seed,'indirect_ood':{'n':indirect_count,'exact_state_accuracy':indirect_ok/indirect_count},'n_each':n,'rows':result,'notes':[
      'All heldout action/predicate/entity symbols disjoint from training by prefix.',
      'Target public rule has ZERO effects: only support transition shows possible edits.',
      'No-op baseline is perfect on invalid half and incorrect on valid half.',
      'Deterministic role-copy baseline is measured, but uses TRUE validity labels (upper bound).',
      'Indirect linked-entity effects are out of scope: source effect arg outside demo action.',
      'This tests transfer from demonstrations, NOT unconstrained future discovery of arbitrary laws.']}


def main():
    a=argparse.ArgumentParser()
    a.add_argument('--checkpoint',default='checkpoints/twm_v23_effect_decoder.pt')
    a.add_argument('--n',type=int,default=200)
    a.add_argument('--seed',type=int,default=837100)
    a.add_argument('--json',default='results_v23/eval.json')
    z=a.parse_args();torch.set_num_threads(min(2,torch.get_num_threads()))
    model=load(z.checkpoint);result=evaluate(model,z.seed,z.n)
    p=Path(z.json);p.parent.mkdir(exist_ok=True,parents=True)
    p.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__': main()
