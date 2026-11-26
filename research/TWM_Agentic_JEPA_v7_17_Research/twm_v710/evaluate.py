"""Independent held-out teacher evaluation only. No inference imports oracle."""
from dataclasses import replace
from pathlib import Path
from random import Random
import argparse,json
import torch
from twm_v75.world import State
from twm_v77.world import make_case,reference_joint,reference_transition
from twm_v77.evaluate import suites
from twm_v79.inference import diagnose as base_diagnose
from .inference import diagnose
from .load import load


def score(model,worlds):
    keys=('exact','baseline_exact','invalid_numeric','baseline_invalid_numeric','opposed_relations',
          'baseline_opposed_relations','joint_reference','joint_exact','no_op_reference','no_op_exact',
          'corrected_baseline_errors','new_errors','retrieval_correct','retrieval_expected')
    r={k:0 for k in keys};r['worlds']=len(worlds)
    for w in worlds:
        target,yes=reference_transition(w);chosen=reference_joint(w)
        got=diagnose(model,w);old=base_diagnose(model.parent,w)
        good=got[:2]==(target,yes) and not got[2]['opposed_relations']
        previous=old[:2]==(target,yes) and not old[2]['opposed_relations']
        r['exact']+=int(good);r['baseline_exact']+=int(previous)
        r['invalid_numeric']+=int(got[2]['invalid_numeric']);r['baseline_invalid_numeric']+=int(old[2]['invalid_numeric'])
        r['opposed_relations']+=int(got[2]['opposed_relations']>0)
        r['baseline_opposed_relations']+=int(old[2]['opposed_relations']>0)
        r['joint_reference']+=int(len(chosen)>=2);r['joint_exact']+=int(good and len(chosen)>=2)
        r['no_op_reference']+=int(not chosen);r['no_op_exact']+=int(good and not chosen)
        r['corrected_baseline_errors']+=int(good and not previous);r['new_errors']+=int(previous and not good)
        *_,loc=model.features(w)
        r['retrieval_correct']+=len(set(loc).intersection(chosen));r['retrieval_expected']+=len(chosen)
    return r


def priority_pairs(model,seed,count=25):
    tested=both=changed=0
    for i in range(count*120):
        scenario=('relation_conflict','resource_conflict')[i%2]
        w=make_case(seed+i,scenario,domain='v710_priority_cf')
        props=list(w.proposals)
        hi=max(range(len(props)),key=lambda j:props[j].priority)
        lo=min(range(len(props)),key=lambda j:props[j].priority)
        props[hi]=replace(w.proposals[hi],priority=w.proposals[lo].priority)
        props[lo]=replace(w.proposals[lo],priority=w.proposals[hi].priority)
        other=replace(w,proposals=tuple(props))
        expected1=reference_transition(w);expected2=reference_transition(other)
        if expected1==expected2:continue
        a=diagnose(model,w);b=diagnose(model,other)
        both+=int(a[:2]==expected1 and b[:2]==expected2 and not a[2]['opposed_relations'] and not b[2]['opposed_relations'])
        changed+=int(a[:2]!=b[:2]);tested+=1
        if tested>=count:break
    return dict(discriminating=tested,both_exact=both,prediction_changed=changed)


def permutation(model,seed,count=20):
    right=0
    for i in range(count):
        w=make_case(seed+i,'mixed',n=9,domain='v710_perm');s=w.state
        rng=Random(seed+i);order=list(range(len(s.entities)));rng.shuffle(order)
        mapping={x:f'renamed_710_{j}' for j,x in enumerate(s.entities)}
        mapping[w.actor]='renamed_actor'
        t=replace(w,actor=mapping[w.actor],state=State(
            tuple(mapping[s.entities[j]] for j in order),
            frozenset((q,mapping[a],mapping[b]) for q,a,b in s.facts),
            tuple(s.stocks[j] for j in order),tuple(s.capacities[j] for j in order)))
        first=diagnose(model,w);second=diagnose(model,t)
        wanted=State(t.state.entities,
            frozenset((p,mapping[a],mapping[b]) for p,a,b in first[0].facts),
            tuple(first[0].stocks[j] for j in order),t.state.capacities)
        right+=int(second[0]==wanted and second[1]==first[1] and second[2]==first[2])
    return dict(total=count,equivariant=right)


def rollout(model,seed,length,baseline=False):
    w=make_case(seed,'mixed',n=7,laws=5,domain='v710_autonomous')
    estimate=w.state;reference=w.state
    error=None;steps=0;correct=0;world_edits=0;selected_edits=0;invalid=False;opposed=0
    effectful_correct=0
    for t in range(length):
        idx=tuple((t+j)%5 for j in range(4))
        props=tuple(w.proposals[j] for j in idx)
        expected=reference_transition(replace(w,state=reference,proposals=props))
        result=(base_diagnose if baseline else diagnose)(model.parent if baseline else model,
                   replace(w,state=estimate,proposals=props))
        right=result[:2]==expected and not result[2]['opposed_relations']
        correct+=int(right)
        world_edits+=int(expected[0]!=reference)
        effectful_correct+=int(right and expected[0]!=reference)
        selected_edits+=result[2]['edits']
        if not right and error is None:error=t+1
        opposed+=int(result[2]['opposed_relations']>0)
        reference=expected[0];estimate=result[0];steps=t+1
        if result[2]['invalid_numeric']:
            invalid=True;break
    return dict(executed=steps,completed=bool(error is None and steps==length),first_error=error,
        exact_steps=correct,teacher_state_change_steps=world_edits,
        exact_change_steps=effectful_correct,model_selected_effects=selected_edits,
        invalid_numeric_stop=invalid,relation_opposition_steps=opposed)


def rollouts(model,seed,episodes=8):
    answer={}
    for horizon in (45,90):
        details=[rollout(model,seed+i,horizon) for i in range(episodes)]
        base=[rollout(model,seed+i,horizon,baseline=True) for i in range(episodes)]
        def summarize(rows):
            return dict(episodes=len(rows),completed=sum(int(e['completed']) for e in rows),
                exact_steps=sum(e['exact_steps'] for e in rows),
                teacher_state_change_steps=sum(e['teacher_state_change_steps'] for e in rows),
                exact_change_steps=sum(e['exact_change_steps'] for e in rows),
                invalid_numeric_stops=sum(int(e['invalid_numeric_stop']) for e in rows),
                opposed_steps=sum(e['relation_opposition_steps'] for e in rows),details=rows)
        answer[str(horizon)]=dict(model=summarize(details),baseline=summarize(base))
    return answer


def evaluate(model,seed=10980000,each=40,episodes=8):
    torch.set_num_threads(1)
    cases=suites(seed,each)
    return dict(seed=seed,world_suites={k:score(model,v) for k,v in cases.items()},
        counterfactual=priority_pairs(model,seed+2000000),
        permutation=permutation(model,seed+3000000),
        autonomous=rollouts(model,seed+4000000,episodes))

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--checkpoint',required=True);a.add_argument('--seed',type=int,default=10980000)
    a.add_argument('--each',type=int,default=40);a.add_argument('--episodes',type=int,default=8)
    a.add_argument('--out',required=True);cfg=a.parse_args()
    result=evaluate(load(cfg.checkpoint),cfg.seed,cfg.each,cfg.episodes)
    p=Path(cfg.out);p.parent.mkdir(exist_ok=True,parents=True)
    p.write_text(json.dumps(result,indent=2,ensure_ascii=False))
    print('exact',sum(s['exact'] for s in result['world_suites'].values()),'baseline',sum(s['baseline_exact'] for s in result['world_suites'].values()),
        'invalid',sum(s['invalid_numeric'] for s in result['world_suites'].values()),
        'opposed',sum(s['opposed_relations'] for s in result['world_suites'].values()),
        'autonomous',[(k,v['model']['completed'],v['baseline']['completed'],v['model']['teacher_state_change_steps']) for k,v in result['autonomous'].items()])
