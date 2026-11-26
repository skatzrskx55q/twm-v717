"""Reference-based first-error attribution, exclusively for diagnostics/training.

Rollouts compare a frozen predictor with the oracle, then stop at the *first*
wrong complete state; prefix states therefore match without oracle correction.
"""
from collections import Counter
from twm_v77.world import reference_joint,reference_transition,write_joint
from twm_v711.dense_world import dense_template
from twm_v712.schedules import scheduled_world

def first_error(model,seed,schedule='scrambled_ood',length=90,amount=1):
    template=dense_template(seed,'v714_diagnostic',amount)
    state=template.state
    ref_changes=0
    for tick in range(length):
        w=scheduled_world(template,state,tick,schedule)
        gold=reference_joint(w)
        goal=write_joint(w,gold)[:2]
        guess=model.selection(w)
        new,yes,diag=write_joint(w,guess)
        ref_changes+=int(goal[0]!=state)
        if (new,yes)!=goal or diag['opposed_relations']:
            gs=set(gold);ps=set(guess)
            return dict(seed=seed,amount=amount,schedule=schedule,step=tick+1,
                omissions=len(gs-ps),extras=len(ps-gs),
                true_count=len(gs),predicted_count=len(ps),
                invalid_numeric=bool(diag['invalid_numeric']),
                opposing_relations=bool(diag['opposed_relations']),
                correct_before=tick,ref_changes_before=ref_changes-int(goal[0]!=state),
                correct_mask=gold,wrong_mask=guess)
        state=new
    return dict(seed=seed,amount=amount,schedule=schedule,step=None,
        omissions=0,extras=0,true_count=0,predicted_count=0,invalid_numeric=False,
        opposing_relations=False,correct_before=length,ref_changes_before=ref_changes,
        correct_mask=(),wrong_mask=())

def summary(rows):
    failed=[r for r in rows if r['step'] is not None]
    return dict(episodes=len(rows),complete=len(rows)-len(failed),first_error_steps=[r['step'] for r in rows],
        with_extra=sum(bool(r['extras']) for r in failed),with_omission=sum(bool(r['omissions']) for r in failed),
        with_both=sum(bool(r['extras'] and r['omissions']) for r in failed),
        invalid_numeric=sum(r['invalid_numeric'] for r in failed),
        opposing_relations=sum(r['opposing_relations'] for r in failed),
        first_error_mean=round(sum(r['step'] for r in failed)/len(failed),2) if failed else None)
