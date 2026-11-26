"""First-error attribution. All ground truth functions are evaluation-only."""
from collections import Counter
from twm_v77.world import reference_joint,write_joint
from twm_v711.dense_world import dense_template
from twm_v712.schedules import scheduled_world


def first_failure(model,seed,schedule='scrambled_ood',length=90,amount=1):
    template=dense_template(seed,'v716_eval',amount)
    state=template.state
    changes=0
    for t in range(length):
        w=scheduled_world(template,state,t,schedule)
        gold=reference_joint(w)
        goal=write_joint(w,gold)[:2]
        pred=model.selection(w)
        new,yes,diag=write_joint(w,pred)
        changes+=int(goal[0]!=state)
        if (new,yes)!=goal or diag['opposed_relations']:
            g=set(gold);p=set(pred)
            return dict(seed=seed,schedule=schedule,amount=amount,first_error=t+1,
                        exact_steps=t,omitted=sorted(map(list,g-p)),extra=sorted(map(list,p-g)),
                        reason='both' if g-p and p-g else 'omission' if g-p else 'extra' if p-g else 'state_only',
                        invalid_numeric=bool(diag['invalid_numeric']),
                        opposing_relations=bool(diag['opposed_relations']),
                        reference_changes_prefix=changes)
        state=new
    return dict(seed=seed,schedule=schedule,amount=amount,first_error=None,exact_steps=length,
                omitted=[],extra=[],reason='complete',invalid_numeric=False,
                opposing_relations=False,reference_changes_prefix=changes)


def summarize(rows):
    failures=[r for r in rows if r['first_error'] is not None]
    return dict(episodes=len(rows),complete=len(rows)-len(failures),
                mean_exact_prefix=round(sum(r['exact_steps'] for r in rows)/len(rows),3),
                omissions=sum(bool(r['omitted']) for r in failures),
                extras=sum(bool(r['extra']) for r in failures),
                both=sum(bool(r['omitted'] and r['extra']) for r in failures),
                invalid_numeric=sum(r['invalid_numeric'] for r in failures),
                opposing_relations=sum(r['opposing_relations'] for r in failures),
                error_reasons=dict(Counter(r['reason'] for r in rows)))
