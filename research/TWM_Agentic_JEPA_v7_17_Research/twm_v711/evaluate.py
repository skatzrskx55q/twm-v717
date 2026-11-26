"""Teacher-based held-out evaluation. Never imported by neural inference."""
import argparse,json
from pathlib import Path
import torch
from twm_v77.world import reference_transition
from twm_v77.evaluate import suites
from twm_v710.evaluate import priority_pairs,permutation
from twm_v710.inference import diagnose as v710_diagnose
from .dense_world import dense_template,scheduled_world
from .inference import diagnose
from .model import load


def evaluate_trajectory(model,seed,length=90,amount=1,parent=False,schedule='standard'):
    template=dense_template(seed,'v711_holdout',amount)
    truth=estimate=template.state
    changed=correct_changed=0;exact=0;first_error=None;invalid=False;opposed_steps=0;executed=0
    for tick in range(length):
        true_case=scheduled_world(template,truth,tick,schedule)
        expected=reference_transition(true_case)
        predicted_case=scheduled_world(template,estimate,tick,schedule)
        prediction=(v710_diagnose(model.parent,predicted_case) if parent else diagnose(model,predicted_case))
        good=prediction[:2]==expected and prediction[2]['opposed_relations']==0
        actually_changes=expected[0]!=truth
        changed+=int(actually_changes);exact+=int(good)
        correct_changed+=int(good and actually_changes)
        if first_error is None and not good:first_error=tick+1
        opposed_steps+=int(prediction[2]['opposed_relations']>0)
        truth=expected[0];estimate=prediction[0];executed=tick+1
        if prediction[2]['invalid_numeric']:
            invalid=True;break
    return dict(completed=(first_error is None and executed==length),first_error=first_error,
        executed=executed,teacher_change_steps=changed,exact_steps=exact,
        exact_change_steps=correct_changed,invalid_stop=invalid,opposed_steps=opposed_steps)


def trajectory_suite(model,seed=940000,episodes=12,lengths=(45,90),amounts=(1,2,3)):
    results={}
    for amount in amounts:
        for length in lengths:
            rows=[];base=[]
            for i in range(episodes):
                s=seed+amount*10000+i
                rows.append(evaluate_trajectory(model,s,length,amount))
                base.append(evaluate_trajectory(model,s,length,amount,parent=True))
            def combine(details):
                return dict(episodes=len(details),completed=sum(int(r['completed']) for r in details),
                    executed=sum(r['executed'] for r in details),
                    teacher_change_steps=sum(r['teacher_change_steps'] for r in details),
                    exact_steps=sum(r['exact_steps'] for r in details),
                    exact_change_steps=sum(r['exact_change_steps'] for r in details),
                    invalid_stops=sum(int(r['invalid_stop']) for r in details),
                    opposite_steps=sum(r['opposed_steps'] for r in details),details=details)
            results[f'amount_{amount}_length_{length}']=dict(model=combine(rows),baseline=combine(base))
    return results


def one_step(model,seed,each=30):
    groups=suites(seed,each);results={}
    for label,worlds in groups.items():
        correct=baseline=invalid=0
        for world in worlds:
            expected=reference_transition(world)
            p=diagnose(model,world);b=v710_diagnose(model.parent,world)
            correct+=int(p[:2]==expected and not p[2]['opposed_relations'])
            baseline+=int(b[:2]==expected and not b[2]['opposed_relations'])
            invalid+=int(p[2]['invalid_numeric'])
        results[label]=dict(total=len(worlds),exact=correct,parent_exact=baseline,invalid=invalid)
    return results


def evaluate(model,seed=940000,episodes=12,each=30):
    torch.set_num_threads(1)
    return dict(seed=seed,episodes=episodes,one_step=one_step(model,seed+100000,each),
        dense_autonomous=trajectory_suite(model,seed+200000,episodes),
        counterfactual=priority_pairs(model,seed+500000,count=20),
        permutation=permutation(model,seed+600000,count=15))

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--checkpoint',required=True)
    a.add_argument('--seed',type=int,default=940000);a.add_argument('--episodes',type=int,default=12)
    a.add_argument('--each',type=int,default=30);a.add_argument('--out',required=True)
    cfg=a.parse_args()
    result=evaluate(load(cfg.checkpoint),cfg.seed,cfg.episodes,cfg.each)
    dest=Path(cfg.out);dest.parent.mkdir(exist_ok=True,parents=True)
    dest.write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print([(key,v['model']['completed'],v['baseline']['completed'],v['model']['teacher_change_steps']) for key,v in result['dense_autonomous'].items()])
