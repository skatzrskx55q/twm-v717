"""Held-out full-world auditing. Teacher is evaluator only."""
import json,argparse
from dataclasses import replace
from pathlib import Path
from random import Random
import torch
from twm_v75.world import State
from twm_v76.train import load as load_v76
from twm_v76.inference import select as select_v76
from .world import make_case,reference_joint,reference_transition,write_joint,SCENARIOS
from .inference import select,diagnose
from .train import load

def independent(model,m):
    """Neural-only ablation: each pretrained v7.5 independent yes>0.5."""
    found=[]
    for j,c in enumerate(__import__('twm_v76.world',fromlist=['single_cases']).single_cases(m)):
        raw,nums,bindings=__import__('twm_v75.world',fromlist=['encode']).encode(c)
        with torch.no_grad():score=model.base(raw,nums,c.law.expr).flatten()
        k=int(score.argmax().item())
        if float(score[k])>.5:found.append((j,k))
    return tuple(found)

def one_winner(model,m):
    with torch.no_grad():
        from twm_v76.world import single_cases
        choices=[]
        for j,c in enumerate(single_cases(m)):
            raw,num,bindings=__import__('twm_v75.world',fromlist=['encode']).encode(c)
            score=model.base(raw,num,c.law.expr).flatten()
            k=int(score.argmax());choices.append((float(score[k]),m.proposals[j].priority,j,k))
        opt=max(choices)
        return ((opt[2],opt[3]),) if opt[0]>.5 else tuple()

def score(model,cases):
    total=len(cases);out=dict(total=total,exact=0,selection_exact=0,
        teacher_multi=0,correct_multi=0,teacher_any=0,correct_nontrivial=0,
        teacher_none=0,correct_none=0,invalid_numeric=0,opposed_relation_writes=0,
        true_edit_count=0,predicted_edit_count=0,independent_exact=0,single_exact=0,
        retrieval_matches=0,retrieval_positives=0)
    for m in cases:
        teacher=reference_joint(m);wanted=reference_transition(m)
        pred=select(model,m);actual,yes,diag=write_joint(m,pred)
        exact=(actual,yes)==wanted and not diag['opposed_relations']
        out['exact']+=int(exact)
        out['selection_exact']+=int(set(teacher)==set(pred))
        out['teacher_multi']+=int(len(teacher)>1)
        out['correct_multi']+=int(len(teacher)>1 and exact)
        out['teacher_any']+=int(len(teacher)>0)
        out['correct_nontrivial']+=int(len(teacher)>0 and exact)
        out['teacher_none']+=int(len(teacher)==0)
        out['correct_none']+=int(len(teacher)==0 and exact)
        out['invalid_numeric']+=int(diag['invalid_numeric'])
        out['opposed_relation_writes']+=int(diag['opposed_relations']>0)
        out['true_edit_count']+=len(teacher)
        out['predicted_edit_count']+=len(pred)
        _,_,candidates=model.features(m)
        out['retrieval_matches']+=len(set(teacher)&set(candidates))
        out['retrieval_positives']+=len(teacher)
        out['independent_exact']+=int(write_joint(m,independent(model,m))[:2]==wanted)
        out['single_exact']+=int(write_joint(m,one_winner(model,m))[:2]==wanted)
    return out

def suites(seed=8800000,each=80):
    configs={
        'familiar_mix':dict(scenarios=SCENARIOS,n=7,laws=4),
        'renamed_world':dict(scenarios=SCENARIOS,n=7,laws=4,domain='fictional_Δ'),
        'large_twelve_entities':dict(scenarios=SCENARIOS,n=12,laws=4),
        'five_laws_ood':dict(scenarios=SCENARIOS,n=8,laws=5),
        'amounts_5_to_8_ood':dict(scenarios=SCENARIOS,n=7,laws=4,amount_ood=True),
        'unseen_boolean_tables':dict(scenarios=SCENARIOS,n=7,laws=4,heldout=True),
        'simultaneous_compatible':dict(scenarios=('compatible',),n=7,laws=4),
        'competing_resource':dict(scenarios=('resource_conflict',),n=7,laws=4),
        'opposing_relations':dict(scenarios=('relation_conflict',),n=7,laws=4),
    }
    return {name:[make_case(seed+z*100000+k,scenario=conf['scenarios'][k%len(conf['scenarios'])],
                  n=conf['n'],laws=conf['laws'],heldout=conf.get('heldout',False),
                  amount_ood=conf.get('amount_ood',False),domain=conf.get('domain',f'audit_{z}')) for k in range(each)]
            for z,(name,conf) in enumerate(configs.items())}

def counterfactual(model,seed=9900000,count=45):
    tested=0;both=0;responded=0;attempts=0
    for k in range(count*150):
        attempts+=1
        m=make_case(seed+k,scenario=('resource_conflict' if k%2 else 'relation_conflict'),n=7,laws=4,domain='counterfactual')
        ps=list(m.proposals); high=max(range(len(ps)),key=lambda j:ps[j].priority)
        low=min(range(len(ps)),key=lambda j:ps[j].priority)
        a=ps[high];b=ps[low]
        ps[high]=replace(a,priority=b.priority);ps[low]=replace(b,priority=a.priority)
        changed=replace(m,proposals=tuple(ps))
        if reference_transition(m)==reference_transition(changed):continue
        left=diagnose(model,m);right=diagnose(model,changed)
        both+=int(left[:2]==reference_transition(m) and right[:2]==reference_transition(changed) and not left[2]['opposed_relations'] and not right[2]['opposed_relations'])
        responded+=int(left[:2]!=right[:2]);tested+=1
        if tested==count:break
    return dict(discriminating=tested,both_exact=both,changed_predictions=responded,attempts=attempts)

def permutation(model,seed=9901000,count=35):
    good=0
    for k in range(count):
        m=make_case(seed+k,'mixed',n=9,laws=4,domain='renaming')
        s=m.state;r=Random(seed+k)
        ix=list(range(len(s.entities)));r.shuffle(ix)
        rename={o:f'permuted/{j}' for j,o in enumerate(s.entities)}
        rename[m.actor]='renamed_actor'
        ss=State(tuple(rename[s.entities[i]] for i in ix),
            frozenset((pred,rename[a],rename[b]) for pred,a,b in s.facts),
            tuple(s.stocks[i] for i in ix),tuple(s.capacities[i] for i in ix))
        alt=replace(m,actor=rename[m.actor],state=ss)
        got=diagnose(model,m);other=diagnose(model,alt)
        expected=State(ss.entities,frozenset((pred,rename[a],rename[b]) for pred,a,b in got[0].facts),
            tuple(got[0].stocks[i] for i in ix),ss.capacities)
        good+=int(other[0]==expected and other[1]==got[1] and other[2]==got[2])
    return dict(total=count,equivariant=good)

def rollout(model,seed,length=45):
    # Same frozen law library and actions for teacher and learner; learner
    # NEVER receives a teacher state. Four of five rules rotate each step.
    full=make_case(seed,'mixed',n=7,laws=5,domain='rollout')
    actual=full.state;target=full.state;first=None;changed=0;exact=0;invalid=False;opposed=0
    for t in range(length):
        ids=[(t+k)%5 for k in range(4)]
        props=tuple(full.proposals[j] for j in ids)
        truecase=replace(full,state=target,proposals=props)
        predcase=replace(full,state=actual,proposals=props)
        want=reference_transition(truecase)
        got=diagnose(model,predcase)
        match=got[:2]==want and not got[2]['opposed_relations']
        exact+=int(match);changed+=int(want[1])
        if first is None and not match:first=t+1
        target=want[0];actual=got[0]
        opposed+=int(got[2]['opposed_relations']>0)
        if got[2]['invalid_numeric']:
            invalid=True;break
    return dict(length=length,executed=t+1,complete=first is None and t+1==length,
                exact_steps=exact,first_error=first,nontrivial_steps=changed,invalid=invalid,opposed_steps=opposed)

def evaluate(model,seed=8800000,each=70,rollouts=10):
    all_suites=suites(seed,each)
    scores={name:score(model,cases) for name,cases in all_suites.items()}
    cf=counterfactual(model,seed+2000000)
    perm=permutation(model,seed+2100000)
    histories={}
    for horizon in (45,90):
        episode=[rollout(model,seed+3000000+k,length=horizon) for k in range(rollouts)]
        histories[str(horizon)]=dict(episodes=rollouts,completed=sum(int(x['complete']) for x in episode),
            exact_steps=sum(x['exact_steps'] for x in episode),nontrivial_steps=sum(x['nontrivial_steps'] for x in episode),
            invalid_episodes=sum(int(x['invalid']) for x in episode),
            episodes_detail=episode)
    return dict(seed=seed,suites=scores,counterfactual=cf,permutation=perm,rollouts=histories)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--checkpoint',required=True);ap.add_argument('--out',required=True);ap.add_argument('--each',type=int,default=70);ap.add_argument('--seed',type=int,default=8800000);ap.add_argument('--rollouts',type=int,default=10);a=ap.parse_args()
    model=load(a.checkpoint);result=evaluate(model,a.seed,a.each,a.rollouts)
    Path(a.out).parent.mkdir(exist_ok=True,parents=True);Path(a.out).write_text(json.dumps(result,indent=2,ensure_ascii=False))
    print('exact',[(name,score['exact'],score['independent_exact'],score['single_exact']) for name,score in result['suites'].items()]);print('cf',result['counterfactual'],'rollouts',[(k,v['completed']) for k,v in result['rollouts'].items()])
