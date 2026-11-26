"""Independent holdouts, targeted counterfactuals and autonomous evaluation."""
from dataclasses import replace
import json
import numpy as np
from .world import (generate_balanced, oracle, predict_case, Case, Clause, Law, NAMES, State)

def batch_cases(model,cases):
    # Use faster neural batch for full evaluation, not per-case forward.
    import torch
    from .world import encode
    import numpy as np
    a,b,c=zip(*(encode(w) for w in cases))
    with torch.no_grad():
        labels=model.predict(torch.tensor(np.stack(a)),torch.tensor(np.stack(b)),torch.tensor(np.stack(c)))
    outcomes=[]
    from .world import oracle
    for case,labels4 in zip(cases,labels):
        rel,dx,dy=map(int,labels4[1:]);ent=case.state.entities
        ix=ent.index(case.x);iy=ent.index(case.y)
        values=list(case.state.stocks)
        delta=(0,-case.law.amount,case.law.amount)
        values[ix]+=delta[dx];values[iy]+=delta[dy]
        facts=set(case.state.facts)
        key=(case.law.effect_predicate,case.x,case.y)
        if rel==1:facts.add(key)
        if rel==2:facts.discard(key)
        predicted=State(ent,frozenset(facts),tuple(values),case.state.capacities)
        expected,event=oracle(case)
        outcomes.append({'correct':predicted==expected and bool(labels4[0])==event,
                         'state_correct':predicted==expected,'event_correct':bool(labels4[0])==event,
                         'numeric_correct':predicted.stocks==expected.stocks,
                         'relations_correct':predicted.facts==expected.facts,
                         'changed':expected!=case.state,
                         'invalid':any(x<0 or x>cap for x,cap in zip(predicted.stocks,case.state.capacities))})
    return {'count':len(outcomes),**{name:sum(int(o[name]) for o in outcomes) for name in ('correct','state_correct','event_correct','numeric_correct','relations_correct','changed','invalid')}}

def counterfactuals(model,seed=8200,count=100):
    rng=np.random.default_rng(seed)
    # Exact same state/action: only relation effect polarity reversed.
    pairs=[]
    cases=generate_balanced(seed,count,domain='magic',amount=2,max_clauses=3)
    for case in cases:
        alternate=replace(case,law=replace(case.law,relation_add=not case.law.relation_add))
        pairs.append((case,alternate))
    r=batch_cases(model,[w for p in pairs for w in p]);return {'pairs':len(pairs),'correct_sides':r['correct'],'total_sides':r['count']}

def renamed_case(case):
    ent=case.state.entities
    names={s:'newobject_'+str(i*13+37) for i,s in enumerate(reversed(ent))}
    names[case.actor]='renamed_actor'
    st=replace(case.state,entities=tuple(names[e] for e in ent),facts=frozenset((p,names.get(a,a),names.get(b,b)) for p,a,b in case.state.facts))
    return replace(case,actor=names[case.actor],x=names[case.x],y=names[case.y],state=st)

def renaming_test(model,seed=8100,count=100):
    cases=generate_balanced(seed,count,domain='biology')
    shuffled=[renamed_case(c) for c in cases]
    a=batch_cases(model,cases);b=batch_cases(model,shuffled)
    return {'original':a['correct'],'renamed':b['correct'],'count':count}

def episode(model,seed=3000,steps=30):
    rng=np.random.default_rng(seed)
    initial=generate_balanced(seed+100000,1,'rooms',n=8)[0]
    pred=ref=initial.state
    exact=0;first_error=None;changed=0
    for t in range(steps):
        x,y=rng.choice(ref.entities,size=2,replace=False)
        mode=('transfer','consume','produce')[int(rng.integers(3))]
        cond=[]
        preds=NAMES['rooms'];slots=[('actor','x'),('actor','y'),('x','y'),('y','x')]
        for k in range(int(rng.integers(1,4))):
            a,b=slots[k]
            got=(preds[k],{'actor':initial.actor,'x':x,'y':y}[a],{'actor':initial.actor,'x':x,'y':y}[b]) in ref.facts
            cond.append(Clause(preds[k],a,b,got if rng.random()<.80 else not got))
        law=Law(tuple(cond),mode,preds[-1],bool(rng.integers(2)),int(rng.integers(1,4)))
        case=Case('rooms',initial.actor,x,y,ref,law)
        ref_next,_=oracle(case)
        case_pred=replace(case,state=pred)
        pred_next,_=predict_case(model,case_pred)
        if ref_next!=ref:changed+=1
        pred,ref=pred_next,ref_next
        if pred==ref:exact+=1
        elif first_error is None:first_error=t+1
    return {'steps':steps,'exact_steps':exact,'first_error':first_error,'fully_correct':first_error is None,'changed_teacher_steps':changed}

def audit(model,seed=8200,large=True):
    suites={
        'seen_rooms':dict(domain='rooms',n=6,max_amount=3,max_clauses=3),
        'domain_magic':dict(domain='magic',n=6,max_amount=3,max_clauses=3),
        'domain_biology':dict(domain='biology',n=6,max_amount=3,max_clauses=3),
        'unseen_names':dict(domain='unseen_opaque',n=6,max_amount=3,max_clauses=3),
        'four_conditions':dict(domain='biology',n=8,max_amount=3,max_clauses=4),
        'amount_4':dict(domain='magic',n=8,amount=4,max_clauses=3),
        'amount_5':dict(domain='magic',n=8,amount=5,max_clauses=3),
        'twenty_entities':dict(domain='warehouse',n=20,max_amount=3,max_clauses=3)
    }
    scores={name:batch_cases(model,generate_balanced(seed+7*i,120 if large else 32,**kwargs)) for i,(name,kwargs) in enumerate(suites.items())}
    episodes=[episode(model,seed+400+i,30) for i in range(12 if large else 3)]
    return {'suites':scores,'counterfactual':counterfactuals(model,seed+200),'renaming':renaming_test(model,seed+300),
      'rollouts':{'count':len(episodes),'full_success':sum(int(e['fully_correct']) for e in episodes),'exact_steps':sum(e['exact_steps'] for e in episodes),'total_steps':sum(e['steps'] for e in episodes),'changed_teacher_steps':sum(e['changed_teacher_steps'] for e in episodes),'episodes':episodes}}

if __name__=='__main__':
    import argparse
    from pathlib import Path
    from .train import load
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--output',required=True);p.add_argument('--seed',type=int,default=8200)
    args=p.parse_args()
    result=audit(load(args.checkpoint),args.seed)
    Path(args.output).write_text(json.dumps(result,indent=2))
    print(json.dumps({k:(v['correct'],v['count']) for k,v in result['suites'].items()}),flush=True)
    print('rollout',result['rollouts']['full_success'],result['rollouts']['exact_steps'],flush=True)
