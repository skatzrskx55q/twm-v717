"""Same held-out worlds and full-state criterion for v7.7 and v7.8.

The teacher is imported HERE for evaluation only, never by inference/model.
"""
from dataclasses import replace
from random import Random
from pathlib import Path
import argparse,json
from twm_v75.world import State
from twm_v77.world import make_case,reference_joint,reference_transition,write_joint,SCENARIOS
from twm_v77.evaluate import suites
from twm_v77.train import load as load_parent
from twm_v78.inference import diagnose as parent_diagnose
from .inference import diagnose
from .train import load


def matched_score(model,base,cases):
    result=dict(worlds=len(cases),exact=0,selection_exact=0,invalid_numeric=0,opposed_relations=0,
        actual_joint=0,correct_joint=0,correct_nontrivial=0,reference_noop=0,correct_noop=0,
        base_exact=0,base_invalid_numeric=0,base_opposed_relations=0,corrected_baseline_errors=0,
        new_errors=0,retrieval_positive=0,retrieval_reached=0)
    for m in cases:
        expected=reference_transition(m);chosen=reference_joint(m)
        got=diagnose(model,m);old=parent_diagnose(base,m)
        right=got[:2]==expected and not got[2]['opposed_relations']
        parent_right=old[:2]==expected and not old[2]['opposed_relations']
        result['exact']+=int(right)
        result['selection_exact']+=int(set(model.selection(m))==set(chosen))
        result['invalid_numeric']+=int(got[2]['invalid_numeric'])
        result['opposed_relations']+=int(got[2]['opposed_relations']>0)
        result['actual_joint']+=int(len(chosen)>=2)
        result['correct_joint']+=int(len(chosen)>=2 and right)
        result['correct_nontrivial']+=int(len(chosen)>=1 and right)
        result['reference_noop']+=int(not chosen)
        result['correct_noop']+=int(not chosen and right)
        result['base_exact']+=int(parent_right)
        result['base_invalid_numeric']+=int(old[2]['invalid_numeric'])
        result['base_opposed_relations']+=int(old[2]['opposed_relations']>0)
        result['corrected_baseline_errors']+=int(right and not parent_right)
        result['new_errors']+=int(parent_right and not right)
        _,_,_,_,loc=model.features(m)
        result['retrieval_positive']+=len(chosen)
        result['retrieval_reached']+=len(set(loc)&set(chosen))
    return result


def rollout(model,seed,length=45,baseline=False):
    world=make_case(seed,'mixed',n=7,laws=5,domain='v78_trajectory')
    estimated=world.state;target=world.state;first=None;correct=0;nontrivial=0;invalid=0;opposed=0
    step=0
    for t in range(length):
        ids=[(t+k)%5 for k in range(4)]
        props=tuple(world.proposals[j] for j in ids)
        pred=replace(world,state=estimated,proposals=props)
        true=replace(world,state=target,proposals=props)
        expected=reference_transition(true)
        got=parent_diagnose(model,pred) if baseline else diagnose(model,pred)
        right=got[:2]==expected and not got[2]['opposed_relations']
        correct+=int(right);nontrivial+=int(expected[1]);step=t+1
        if not right and first is None:first=t+1
        target=expected[0];estimated=got[0]
        opposed+=int(got[2]['opposed_relations']>0)
        if got[2]['invalid_numeric']:
            invalid=1;break
    return dict(executed=step,full=bool(first is None and step==length),first_error=first,
                exact_steps=correct,nontrivial_steps=nontrivial,invalid=bool(invalid),opposed_steps=opposed)


def trajectory_suite(model,seed,episodes=12):
    out={}
    for horizon in (45,90):
        ep=[rollout(model,seed+k,horizon) for k in range(episodes)]
        out[str(horizon)]=dict(completed=sum(int(x['full']) for x in ep),episodes=episodes,
            exact_steps=sum(x['exact_steps'] for x in ep),
            nontrivial_steps=sum(x['nontrivial_steps'] for x in ep),
            invalid_episodes=sum(int(x['invalid']) for x in ep), details=ep)
    return out


def counterfactual(model,seed,count=40):
    tested=0;both=0;changed=0
    for i in range(count*180):
        m=make_case(seed+i,'resource_conflict' if i%2 else 'relation_conflict',domain='v78_cf')
        proposals=list(m.proposals)
        hi=max(range(len(proposals)),key=lambda x:proposals[x].priority)
        low=min(range(len(proposals)),key=lambda x:proposals[x].priority)
        proposals[hi]=replace(proposals[hi],priority=m.proposals[low].priority)
        proposals[low]=replace(proposals[low],priority=m.proposals[hi].priority)
        other=replace(m,proposals=tuple(proposals))
        a=reference_transition(m);b=reference_transition(other)
        if a==b:continue
        p=diagnose(model,m);q=diagnose(model,other)
        both+=int(p[:2]==a and q[:2]==b and not p[2]['opposed_relations'] and not q[2]['opposed_relations'])
        changed+=int(p[:2]!=q[:2]);tested+=1
        if tested>=count:break
    return dict(discriminating=tested,both_exact=both,prediction_changed=changed)


def permutation(model,seed,count=35):
    good=0
    for k in range(count):
        m=make_case(seed+k,'mixed',n=9,domain='v78_perm')
        s=m.state;r=Random(seed+k);indices=list(range(len(s.entities)));r.shuffle(indices)
        names={old:'v78_renamed_'+str(i) for i,old in enumerate(s.entities)}
        names[m.actor]='v78_renamed_actor'
        other=replace(m,actor=names[m.actor],state=State(tuple(names[s.entities[i]] for i in indices),
            frozenset((pred,names[a],names[b]) for pred,a,b in s.facts),
            tuple(s.stocks[i] for i in indices),tuple(s.capacities[i] for i in indices)))
        got=diagnose(model,m);second=diagnose(model,other)
        expected=State(other.state.entities,frozenset((pred,names[a],names[b]) for pred,a,b in got[0].facts),
            tuple(got[0].stocks[i] for i in indices),other.state.capacities)
        good+=int(second[0]==expected and second[1]==got[1] and second[2]==got[2])
    return dict(total=count,equivariant=good)


def evaluate(model,seed=9900000,each=60,rollouts=12):
    base=model.parent
    groups=suites(seed,each)
    return dict(seed=seed,suites={name:matched_score(model,base,cases) for name,cases in groups.items()},
        counterfactual=counterfactual(model,seed+2000000),permutation=permutation(model,seed+2100000),
        autonomous=trajectory_suite(model,seed+3000000,rollouts))

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--checkpoint',required=True);a.add_argument('--seed',type=int,default=9900000);a.add_argument('--each',type=int,default=60);a.add_argument('--rollouts',type=int,default=12);a.add_argument('--out',required=True);args=a.parse_args()
    result=evaluate(load(args.checkpoint),args.seed,args.each,args.rollouts)
    Path(args.out).parent.mkdir(exist_ok=True,parents=True)
    Path(args.out).write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print('suites',[(name,s['exact'],s['base_exact']) for name,s in result['suites'].items()])
    print('cf',result['counterfactual'],'autonomous',[(k,v['completed'],v['invalid_episodes']) for k,v in result['autonomous'].items()])
