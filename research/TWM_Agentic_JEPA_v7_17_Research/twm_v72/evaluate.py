"""Held-out tests of candidate-address forecasts (all seed groups fixed)."""
import argparse,json
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch
from .world import (Clause,Law,State,Case,candidates,world_dataset,reference_transition,
                    reference_pair,predict,atom)
from .train import load


def score_worlds(model,cases):
    ncorrect=nchange=correct_change=falsechange=miss=0
    pair_tp=pair_fn=pair_fp=0
    for c in cases:
        expected,e=reference_transition(c)
        got,g=predict(model,c)
        correct=expected==got and e==g
        ncorrect+=correct;nchange+=e;correct_change+=int(correct and e)
        falsechange+=int(g and not e);miss+=int(e and not g)
        # Candidate-level event output is logged separately from full-state edits.
        from .world import encode_pairs
        x,y,z,p=encode_pairs(c)
        output=model.predict(torch.from_numpy(x),torch.from_numpy(y),torch.from_numpy(z))
        for (u,v),row in zip(p,output):
            truth=reference_pair(c,u,v)[0];pred=row[0]
            pair_tp+=int(truth==1 and pred==1)
            pair_fn+=int(truth==1 and pred==0)
            pair_fp+=int(truth==0 and pred==1)
    return {'worlds':len(cases),'exact_state_event':ncorrect,'nontrivial_worlds':nchange,
            'correct_nontrivial':correct_change,'false_accept_worlds':falsechange,
            'missed_accept_worlds':miss,'pair_tp':pair_tp,'pair_fn':pair_fn,'pair_fp':pair_fp}


def remap(c,seed):
    rng=np.random.default_rng(seed)
    old=list(c.state.entities);tmp=[f'new_name_{seed}_{i}' for i in range(len(old))]
    rng.shuffle(tmp);m=dict(zip(old,tmp));m[c.actor]='new_actor_'+str(seed)
    shuffled=rng.permutation(len(old));ents=tuple(m[old[i]] for i in shuffled)
    stocks=tuple(c.state.stocks[i] for i in shuffled)
    caps=tuple(c.state.capacities[i] for i in shuffled)
    facts=frozenset((p,m[a],m[b]) for p,a,b in c.state.facts)
    return replace(c,actor=m[c.actor],state=State(ents,facts,stocks,caps))


def counterfactuals(model,seed=7950,count=100):
    cs=world_dataset(seed,count*2,'magic',n=8)
    pairs=[]
    for c in cs:
        if not reference_transition(c)[1]:continue
        # The effect's target is initially present, so flipping add/remove
        # must change the correct result of this accepted candidate.
        pos=[(u,v) for u,v in candidates(c) if reference_pair(c,u,v)[0]]
        if len(pos)!=1:continue
        from .world import effect_fact
        f=effect_fact(c,*pos[0])
        s=replace(c.state,facts=frozenset(set(c.state.facts)|{f}))
        a=replace(c,state=s,law=replace(c.law,relation_add=True))
        b=replace(c,state=s,law=replace(c.law,relation_add=False))
        if reference_transition(a)[0] == reference_transition(b)[0]:continue
        pairs.append((a,b))
        if len(pairs)>=count:break
    good=sum(reference_transition(a)==predict(model,a) and reference_transition(b)==predict(model,b) for a,b in pairs)
    return {'pairs':len(pairs),'both_exact':good}


def build_rollout(seed,length=35,n_pairs=1,amount_max=3):
    """Preplan laws for an autonomous rollout (none depend on model output)."""
    rng=np.random.default_rng(seed)
    actor='character_'+str(seed)
    entities=tuple(f'entity_{seed}_{j}' for j in range(n_pairs*2+3))
    facts=set()
    for j in range(n_pairs):
        u,v=entities[2*j:2*j+2]
        facts.update({('holds',actor,u),('near',actor,v),('fits',u,v)})
    cap=tuple([12]*len(entities));stock=tuple([6]*len(entities))
    state=State(entities,frozenset(facts),stock,cap)
    clauses=(Clause('holds','actor','u'),Clause('near','actor','v'),Clause('fits','u','v'))
    laws=[]
    for i in range(length):
        mode=('transfer','consume','produce')[int(rng.integers(3))]
        laws.append(Law(clauses,mode,int(rng.integers(1,amount_max+1)),'opened',bool(rng.integers(2)),bool(rng.integers(2))))
    return actor,state,laws


def rollout(model,seed,length=35,n_pairs=1):
    actor,expected,predict_state,laws=None,None,None,None
    actor,initial,laws=build_rollout(seed,length,n_pairs)
    expected=initial;actual=initial;correct=0;prefix=0;nontrivial=0
    still=True;invalid=0;halted_at=None
    for step_idx,law in enumerate(laws):
        a=Case('rollout',actor,expected,law);b=Case('rollout',actor,actual,law)
        new_expected,ev=reference_transition(a)
        next_pred,pr=predict(model,b)
        if ev:nontrivial+=1
        eq=(new_expected==next_pred and ev==pr)
        correct+=int(eq)
        if still and eq:prefix+=1
        else:still=False
        invalid+=int(any(v<0 or v>c for v,c in zip(next_pred.stocks,next_pred.capacities)))
        expected=new_expected;actual=next_pred
        if invalid:
            halted_at=step_idx+1
            break  # No repair: invalid predicted state cannot be reused in supported interface.
    return {'steps':length,'exact_steps':correct,'prefix':prefix,'fully_correct':prefix==length,
            'oracle_nontrivial':nontrivial,'invalid_predicted_states':invalid,'halted_at':halted_at}


def run(model,seed=7950):
    torch.set_num_threads(2)
    groups={
        'familiar_rooms':('rooms',6,None,None),
        'new_magic_names':('magic',6,None,None),
        'opaque_names_10':('opaque',10,None,None),
        'biology_four_clauses_12':('biology',12,None,4),
        'amount_6_ood':('warehouse',6,6,None),
        'amount_9_ood':('factory',8,9,None),
    }
    output={'heldout':{}}
    for i,(name,params) in enumerate(groups.items()):
        output['heldout'][name]=score_worlds(model,world_dataset(seed+i*19,120,*params[:2],amount=params[2],clauses=params[3]))
    output['counterfactual_relation']=counterfactuals(model,seed+888,60)
    source=world_dataset(seed+921,80,'opaque',n=8)
    output['renaming']={'cases':len(source),'equivariant':sum(predict(model,remap(c,i))==remap_prediction(model,c,i) for i,c in enumerate(source))}
    rolls={}
    for pairs in (1,2):
        items=[rollout(model,seed+700+i,length=35,n_pairs=pairs) for i in range(12)]
        rolls[f'{pairs}_active_pairs']={'episodes':len(items),'full':sum(x['fully_correct'] for x in items),
              'exact_steps':sum(x['exact_steps'] for x in items),
              'prefix_mean':round(sum(x['prefix'] for x in items)/len(items),2),
              'oracle_nontrivial':sum(x['oracle_nontrivial'] for x in items),
              'invalid_states':sum(x['invalid_predicted_states'] for x in items)}
    output['rollout']=rolls
    return output


def remap_prediction(model,c,seed):
    """Equivariance check compares mapped expected model state, not reference."""
    a,event=predict(model,c)
    rem=remap(c,seed)
    old=list(c.state.entities);new=list(rem.state.entities)
    # Map by the unique stocks/caps and names? Rebuild same shuffle directly.
    rng=np.random.default_rng(seed)
    tmp=[f'new_name_{seed}_{i}' for i in range(len(old))];rng.shuffle(tmp)
    m=dict(zip(old,tmp));m[c.actor]='new_actor_'+str(seed)
    expected=State(rem.state.entities,frozenset((p,m[u],m[v]) for p,u,v in a.facts),
                   tuple(a.stocks[old.index(next(k for k,val in m.items() if val==e))] for e in new),
                   tuple(a.capacities[old.index(next(k for k,val in m.items() if val==e))] for e in new))
    return expected,event

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--checkpoint',required=True);ap.add_argument('--out',required=True);ap.add_argument('--seed',type=int,default=7950)
    a=ap.parse_args();m=load(a.checkpoint);res=run(m,a.seed)
    Path(a.out).write_text(json.dumps(res,ensure_ascii=False,indent=2))
    print(json.dumps(res,ensure_ascii=False,indent=2))
