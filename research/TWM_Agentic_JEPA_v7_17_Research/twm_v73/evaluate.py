"""Independent graph-model benchmark and autonomous rollout; teacher is eval-only."""
import argparse, json
from dataclasses import replace
from pathlib import Path
import torch
from twm_v72.world import Case,State,Law,world_dataset,reference_transition,reference_pair,candidates
from twm_v72.evaluate import build_rollout,remap
from .world import predict, encode_graph
from .train import load

def score(model,cases):
    exact=events=correct_event=invalid=0
    for c in cases:
        want,event=reference_transition(c)
        got,estimated=predict(model,c)
        exact+=int((want,event)==(got,estimated))
        events+=int(event);correct_event+=int(event and (want,event)==(got,estimated))
        invalid+=int(any(s<0 or s>cap for s,cap in zip(got.stocks,got.capacities)))
    return {'worlds':len(cases),'exact_state_event':exact,'nontrivial_worlds':events,'correct_nontrivial':correct_event,'invalid_states':invalid}

def rollout(model,seed,length=35,n_pairs=1):
    actor,initial,laws=build_rollout(seed,length,n_pairs)
    expected=initial;actual=initial;prefix=0;exact=0;invalid=0;still=True
    for i,law in enumerate(laws):
        goal=reference_transition(Case('rollout',actor,expected,law))
        observed=predict(model,Case('rollout',actor,actual,law))
        match=(goal==observed)
        exact+=int(match)
        if match and still:prefix+=1
        else:still=False
        expected=goal[0];actual=observed[0]
        if any(v<0 or v>cap for v,cap in zip(actual.stocks,actual.capacities)):
            invalid+=1;break
    return {'prefix':prefix,'full':prefix==length,'exact_steps':exact,'invalid':invalid}

def counterfactual(model,seed,count=30):
    cases=world_dataset(seed,count*3,'magic',n=9)
    good=0;considered=0
    for c in cases:
        if not reference_transition(c)[1]:continue
        chosen=[(u,v) for u,v in candidates(c) if reference_pair(c,u,v)[0]]
        if len(chosen)!=1:continue
        u,v=chosen[0]
        f=(c.law.effect_predicate,v,u) if c.law.reverse_effect else (c.law.effect_predicate,u,v)
        cc=replace(c,state=replace(c.state,facts=frozenset(set(c.state.facts)|{f})))
        a=replace(cc,law=replace(cc.law,relation_add=True))
        b=replace(cc,law=replace(cc.law,relation_add=False))
        if reference_transition(a)==reference_transition(b):continue
        good+=int(reference_transition(a)==predict(model,a) and reference_transition(b)==predict(model,b))
        considered+=1
        if considered>=count:break
    return {'pairs':considered,'both_correct':good}

def run(model,seed=97300,n_per_group=80,episodes=10):
    torch.set_num_threads(1)
    cfg={'rooms':('rooms',6,None,None),'magic_new_names':('magic',8,None,None),
         'opaque_12_entities':('opaque',12,None,None),'biology_four_clauses':('biology',12,None,4),
         'warehouse_amount_6':('warehouse',8,6,None),'factory_amount_9':('factory',8,9,None),
         'opaque_20_entities':('opaque',20,None,None)}
    groups={}
    for idx,(key,(domain,n,amount,clauses)) in enumerate(cfg.items()):
        cases=world_dataset(seed+idx*123,n_per_group,domain,n=n,amount=amount,clauses=clauses)
        groups[key]=score(model,cases)
    src=world_dataset(seed+800,30,'opaque',n=9)
    equiv=sum(predict(model,remap(c,i))==_rename_model_prediction(model,c,i) for i,c in enumerate(src))
    histories={}
    for length in (35,90):
        for p in (1,2):
            test=[rollout(model,seed+1000+i,length=length,n_pairs=p) for i in range(episodes)]
            histories[f'{length}_steps_{p}_pairs']={'episodes':episodes,'fully_correct':sum(q['full'] for q in test),
                'total_exact_steps':sum(q['exact_steps'] for q in test),'mean_prefix':round(sum(q['prefix'] for q in test)/episodes,2),
                'invalid_states':sum(q['invalid'] for q in test)}
    return {'groups':groups,'counterfactual':counterfactual(model,seed+700,30),
            'renaming':{'cases':len(src),'equivariant':equiv},'histories':histories}

def _rename_model_prediction(model, c,seed):
    import numpy as np
    rng=np.random.default_rng(seed);old=list(c.state.entities)
    new=[f'new_name_{seed}_{i}' for i in range(len(old))];rng.shuffle(new)
    mapping=dict(zip(old,new));mapping[c.actor]='new_actor_'+str(seed)
    guess,e=predict(model,c)
    perm=rng.permutation(len(old))
    expected=State(tuple(mapping[old[i]] for i in perm),
                   frozenset((p,mapping[u],mapping[v]) for p,u,v in guess.facts),
                   tuple(guess.stocks[i] for i in perm),tuple(guess.capacities[i] for i in perm))
    return expected,e

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint');p.add_argument('--base-checkpoint');p.add_argument('--ablate-messages',action='store_true');p.add_argument('--out',required=True)
    p.add_argument('--seed',type=int,default=97300);p.add_argument('--group-size',type=int,default=80);p.add_argument('--episodes',type=int,default=10)
    a=p.parse_args()
    if bool(a.checkpoint)==bool(a.base_checkpoint):p.error('Choose exactly one of --checkpoint or --base-checkpoint')
    if a.base_checkpoint:
        from .model import ObjectGraphEditor
        from twm_v72.train import load as load_old
        model=ObjectGraphEditor().load_base(load_old(a.base_checkpoint))
    else:model=load(a.checkpoint)
    if a.ablate_messages:
        from .train import NoMessageEditor
        model.object_context=NoMessageEditor.object_context.__get__(model,type(model))
    res=run(model,a.seed,a.group_size,a.episodes)
    Path(a.out).write_text(json.dumps(res,ensure_ascii=False,indent=2));print(json.dumps(res,ensure_ascii=False,indent=2))
