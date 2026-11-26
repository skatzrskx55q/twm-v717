"""Disjoint world audits for learned multi-law arbitration.

The reference is used EXCLUSIVELY here for evaluation. Baseline is a simple
EXTERNAL symbolic priority heuristic applied to v7.5 neural predictions;
it is NOT the proposed v7.6 inference. Counterfactuals filter for genuinely
different teacher states. All sets selected from fixed new seed ranges.
"""
from dataclasses import replace
import argparse,json
from pathlib import Path
from twm_v75.world import encode
from .world import (MultiCase,make_case,reference_winner,reference_transition,
                    apply_choice,single_cases,State)
from .inference import predict,select
from .train import load,sample

def baseline_choice(model,m):
    candidate=[]
    for j,c in enumerate(single_cases(m)):
        raw,num,bindings=encode(c)
        with __import__('torch').no_grad(): p=model.base(raw,num,c.law.expr).flatten()
        for k,v in enumerate(p):
            if float(v)>=.5:candidate.append((m.proposals[j].priority,j,k))
    if not candidate:return None
    _,j,k=max(candidate)
    return j,k

def audit_suite(seed=7600000,each=75):
    suites={
        'familiar_three_laws':{},
        'renamed_domain':dict(domain='unknown_Ω'),
        'heldout_boolean_tables':dict(heldout=True),
        'four_laws':dict(laws=4),
        'large_ten_entities':dict(n=10),
        'amount_6_plus':dict(amount_ood=True),
        'priority_values_5_plus':dict(priority_ood=True),
        'five_laws_unseen_tables':dict(laws=5,heldout=True,n=8),
    }
    return {name:[sample(seed+idx*10000+k,opts.get('domain',f'evaluation_{idx}'),**{kk:vv for kk,vv in opts.items() if kk!='domain'}) for k in range(each)] for idx,(name,opts) in enumerate(suites.items())}

def score(model,cases,include_baseline=True):
    rec=dict(total=len(cases),exact_full_state=0,selection_exact=0,nontrivial=0,
             correct_nontrivial=0,no_op=0,correct_no_op=0,conflict_worlds=0,
             correct_conflict=0,invalid_numeric=0)
    if include_baseline:rec['baseline_exact_full_state']=0
    for m in cases:
        goal=reference_transition(m);chosen=reference_winner(m)
        got=predict(model,m)
        correct=got==goal
        rec['exact_full_state']+=int(correct)
        rec['selection_exact']+=int(select(model,m)==chosen)
        rec['nontrivial']+=int(chosen is not None)
        rec['correct_nontrivial']+=int(correct and chosen is not None)
        rec['no_op']+=int(chosen is None)
        rec['correct_no_op']+=int(correct and chosen is None)
        is_conflict=False
        # This diagnostic uses training/eval-only reference labels.
        from twm_v75.world import truth,numeric_legal,enumerate_bindings
        valid=0
        for c in single_cases(m):
            for u,v,w in enumerate_bindings(c):
                valid+=int(truth(c.law.expr,c,u,v,w) and numeric_legal(c,u,v))
        is_conflict=(valid>1)
        rec['conflict_worlds']+=int(is_conflict)
        rec['correct_conflict']+=int(is_conflict and correct)
        rec['invalid_numeric']+=int(any(x<0 or x>cap for x,cap in zip(got[0].stocks,got[0].capacities)))
        if include_baseline:
            rec['baseline_exact_full_state']+=int(apply_choice(m,baseline_choice(model,m))==goal)
    return rec

def priority_counterfactual(model,seed=7700000,count=60):
    attempts=0;comparisons=0;changed=0;both=0
    for k in range(count*150):
        attempts+=1
        m=sample(seed+k,'priority_cf')
        first=reference_winner(m)
        if first is None:continue
        p=list(m.proposals)
        # Swap the highest/lowest rule priority, keep ALL world facts identical.
        hi=max(range(len(p)),key=lambda j:p[j].priority)
        lo=min(range(len(p)),key=lambda j:p[j].priority)
        p[hi]=replace(p[hi],priority=m.proposals[lo].priority)
        p[lo]=replace(p[lo],priority=m.proposals[hi].priority)
        other=replace(m,proposals=tuple(p))
        a=reference_transition(m);b=reference_transition(other)
        if a==b:continue
        aa=predict(model,m);bb=predict(model,other)
        comparisons+=1;changed+=int(aa!=bb);both+=int(aa==a and bb==b)
        if comparisons>=count:break
    return dict(discriminating_pairs=comparisons,both_correct=both,prediction_changed=changed,attempts=attempts)

def opposing_same_pair(model,seed=7900000,count=40):
    """Filter test-only worlds with two valid rules whose relational effects
    disagree on exactly the same bound pair (and share output predicate).
    """
    from twm_v75.world import truth,numeric_legal,enumerate_bindings
    found=[];tried=0
    for k in range(count*500):
        tried+=1
        m=sample(seed+k,'opposing_same_pair')
        valid=[]
        for j,c in enumerate(single_cases(m)):
            for z,(u,v,w) in enumerate(enumerate_bindings(c)):
                if truth(c.law.expr,c,u,v,w) and numeric_legal(c,u,v):
                    valid.append((j,u,v,c.law.relation_add))
        pairwise=any((a[1],a[2])==(b[1],b[2]) and a[3]!=b[3] for i,a in enumerate(valid) for b in valid[i+1:])
        if pairwise:found.append(m)
        if len(found)>=count:break
    result=score(model,found)
    result['attempted']=tried
    return result

def renaming_equivariance(model,seed=7800000,count=40):
    ok=0
    from random import Random
    for j in range(count):
        m=sample(seed+j,'rename_equiv',n=7)
        s=m.state;r=Random(seed+j+100)
        idx=list(range(len(s.entities)));r.shuffle(idx)
        rename={s.entities[i]:f'changed_obj_{i}' for i in range(len(s.entities))}
        rename[m.actor]='new_actor'
        def translate(f):return f[0],rename[f[1]],rename[f[2]]
        ns=State(tuple(rename[s.entities[i]] for i in idx),frozenset(translate(x) for x in s.facts),
                 tuple(s.stocks[i] for i in idx),tuple(s.capacities[i] for i in idx))
        mm=replace(m,actor=rename[m.actor],state=ns)
        got=predict(model,m);other=predict(model,mm)
        expected=State(ns.entities,frozenset(translate(x) for x in got[0].facts),
                       tuple(got[0].stocks[i] for i in idx),ns.capacities)
        ok+=int(other==(expected,got[1]))
    return dict(total=count,equivariant=ok)

def rollout(model,seed,length=45):
    # Fixed law library; only predicted/teacher states evolve. Each time tick
    # rotates which three of five laws compete, WITHOUT regenerating facts.
    original=sample(seed,'rollout',laws=5,n=6)
    actual=original.state;expected=original.state
    first_wrong=None;exact_steps=0;nontrivial=0;invalid_steps=0;executed=0
    for step in range(length):
        ids=[(step+j)%5 for j in range(3)]
        props=tuple(original.proposals[i] for i in ids)
        a=replace(original,state=actual,proposals=props)
        b=replace(original,state=expected,proposals=props)
        want=reference_transition(b);got=predict(model,a)
        executed+=1;exact_steps+=int(want==got);nontrivial+=int(want[1]);
        if first_wrong is None and want!=got:first_wrong=step+1
        expected=want[0];actual=got[0]
        if any(x<0 or x>cap for x,cap in zip(actual.stocks,actual.capacities)):
            invalid_steps+=1;break
    return dict(length=length,executed=executed,full=(first_wrong is None and executed==length),
                prefix=length if first_wrong is None and executed==length else (first_wrong-1 if first_wrong else executed),
                exact_steps=exact_steps,nontrivial_actions=nontrivial,invalid_steps=invalid_steps)

def evaluate(model,seed=7600000,each=75):
    suites=audit_suite(seed,each)
    scores={name:score(model,cs) for name,cs in suites.items()}
    cf=priority_counterfactual(model,seed+120000,count=45)
    renaming=renaming_equivariance(model,seed+150000,count=35)
    opposing=opposing_same_pair(model,seed+170000,count=35)
    rollouts={}
    for horizon in (45,90):
        hist=[rollout(model,seed+300000+i,length=horizon) for i in range(12)]
        rollouts[str(horizon)]=dict(episodes=12,length=horizon,complete=sum(q['full'] for q in hist),
                                     exact_steps=sum(q['exact_steps'] for q in hist),
                                     nontrivial_actions=sum(q['nontrivial_actions'] for q in hist),
                                     invalid_episodes=sum(bool(q['invalid_steps']) for q in hist),
                                     histories=hist)
    return dict(seed=seed,world_suites=scores,priority_counterfactual=cf,renaming=renaming,opposing_same_pair=opposing,rollouts=rollouts)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--checkpoint',required=True);ap.add_argument('--out',required=True);ap.add_argument('--seed',type=int,default=7600000);ap.add_argument('--each',type=int,default=75);a=ap.parse_args()
    model=load(a.checkpoint);report=evaluate(model,a.seed,a.each)
    Path(a.out).parent.mkdir(exist_ok=True,parents=True)
    Path(a.out).write_text(json.dumps(report,indent=2,ensure_ascii=False))
    print(json.dumps({name:{k:v for k,v in val.items() if k in ('exact_full_state','baseline_exact_full_state','conflict_worlds','correct_conflict')} for name,val in report['world_suites'].items()},indent=2))
    print('cf',report['priority_counterfactual'],'rollouts',{k:{a:b for a,b in d.items() if a!='histories'} for k,d in report['rollouts'].items()})
