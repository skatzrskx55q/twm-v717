"""Supervised final-state training; teacher imported only here.

Run from project root: python -m twm_v56.train --steps 300 --seed 60
"""
import argparse
import json
from pathlib import Path
import random
import torch
from twm_v55.scenarios import training_world
from twm_v55.holdout import novel_effect_world,law_flip_pair
from twm_v54.scenarios import eight_step_story
from twm_v54.teacher import reference_next
from twm_v56.scenarios import collision_world
from twm_v56.model import FinalFactModel
from twm_v56.inference import predict, rollout
from twm_v55.inference import build_query


def final_labels(world,query,gold):
    # End-state labels: no per-template oracle decisions supplied to the model.
    labels=[]
    for atom in query.atoms:
        if atom not in world.facts and atom in gold.facts: labels.append(1)
        elif atom in world.facts and atom not in gold.facts: labels.append(2)
        else: labels.append(0)
    return torch.tensor(labels,dtype=torch.long)


def training_sample(rng):
    seed=rng.randrange(0,1_000_000)
    kind=rng.random()
    if kind<.68: return collision_world(seed)
    if kind<.85: return training_world(seed,force=rng.choice((True,False,None)))
    return novel_effect_world(seed,kind=rng.choice(('samepred','fourth','reverse')))


def frozen_features(model,world,action):
    q=build_query(world,action)
    with torch.no_grad():
        X=model.features(q).detach()
    y=final_labels(world,q,reference_next(world,action))
    return X,y


def train(model,*,seed,steps=300,batch=5,lr=.002):
    torch.manual_seed(seed)
    for p in model.base.parameters():p.requires_grad_(False)
    rng=random.Random(seed)
    optimiser=torch.optim.AdamW(model.arbitrator.parameters(),lr=lr,weight_decay=.001)
    history=[]
    # Reuse an offline bank to keep the learning experiment cheap and fully
    # reproducible; test seeds are strictly disjoint from its seed range.
    bank=[frozen_features(model,*training_sample(rng)) for _ in range(420)]
    for i in range(steps):
        optimiser.zero_grad(set_to_none=True)
        selected=rng.choices(bank,k=batch)
        losses=[]
        for feat,y in selected:
            logits=model.arbitrator(feat)
            losses.append(torch.nn.functional.cross_entropy(logits,y,
                           weight=logits.new_tensor([1.,15.,15.])))
        loss=torch.stack(losses).mean()
        loss.backward();optimiser.step()
        if i%25==0 or i==steps-1:
            history.append([i,round(float(loss.detach()),5)])
    return history


@torch.no_grad()
def assess(model,generator,*,start=50_000_000,count=120):
    exact=changed=changed_exact=noops=noop_exact=tp=fp=fn=0
    for seed in range(start,start+count):
        w,a=generator(seed)
        gold=reference_next(w,a)
        got,_=predict(model,w,a)
        correct=gold.facts==got.facts
        exact+=int(correct)
        is_change=gold.facts!=w.facts
        if is_change: changed+=1;changed_exact+=int(correct)
        else: noops+=1;noop_exact+=int(correct)
        gt=w.facts^gold.facts;est=w.facts^got.facts
        tp+=len(gt&est);fp+=len(est-gt);fn+=len(gt-est)
    return {'exact':exact,'total':count,'changes':changed,
            'changed_exact':changed_exact,'no_ops':noops,'no_op_exact':noop_exact,
            'edit_tp':tp,'edit_fp':fp,'edit_fn':fn}


@torch.no_grad()
def paired_assess(model,*,start=55_000_000,count=80):
    both=changed=0
    for seed in range(start,start+count):
        (w,a),(alt,b)=law_flip_pair(seed)
        g=reference_next(w,a);ga=reference_next(alt,b)
        if g.facts==ga.facts:continue
        pred,_=predict(model,w,a);predalt,_=predict(model,alt,b)
        both+=int(pred.facts==g.facts and predalt.facts==ga.facts)
        changed+=1
    return {'both_exact':both,'discriminating_pairs':changed}


@torch.no_grad()
def story(model):
    w,actions=eight_step_story()
    predicted=rollout(model,w,actions)
    n=0
    for a,p in zip(actions,predicted):
        w=reference_next(w,a)
        n+=int(w.facts==p.facts)
    return {'correct':n,'total':len(actions)}


def run(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    m=FinalFactModel()
    base=torch.load(args.base,map_location='cpu',weights_only=True)
    m.base.load_state_dict(base['state_dict'])
    history=train(m,seed=args.seed,steps=args.steps,batch=args.batch)
    m.eval()
    results={
       'version':'v5.6 research', 'seed':args.seed,'base_checkpoint':str(args.base),
       'steps':args.steps,'batch':args.batch,'train_loss':history,
       'evaluation':{
         'new_collision':assess(m,collision_world,start=50_000_000,count=args.eval_count),
         'original_samepred':assess(m,lambda s:novel_effect_world(s,kind='samepred'),start=31_000_000,count=100),
         'new_samepred':assess(m,lambda s:novel_effect_world(s,kind='samepred'),start=51_000_000,count=args.eval_count),
         'new_reverse':assess(m,lambda s:novel_effect_world(s,kind='reverse'),start=52_000_000,count=args.eval_count),
         'new_fourth':assess(m,lambda s:novel_effect_world(s,kind='fourth'),start=53_000_000,count=args.eval_count),
         'new_familiar':assess(m,training_world,start=54_000_000,count=args.eval_count),
         'flip_pairs':paired_assess(m), 'eight_step':story(m)
       }
    }
    Path(args.output).parent.mkdir(exist_ok=True,parents=True)
    Path(args.output).write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n')
    Path(args.checkpoint).parent.mkdir(exist_ok=True,parents=True)
    torch.save({'state_dict':m.state_dict(),'seed':args.seed,'steps':args.steps,
                'base':str(args.base)},args.checkpoint)
    print(json.dumps(results,ensure_ascii=False,indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--seed',type=int,default=60)
    ap.add_argument('--steps',type=int,default=350)
    ap.add_argument('--batch',type=int,default=5)
    ap.add_argument('--eval-count',type=int,default=80)
    ap.add_argument('--base',default='checkpoints/v55_seed57_template.pt')
    ap.add_argument('--output',default='results_v56/seed60.json')
    ap.add_argument('--checkpoint',default='checkpoints/v56_seed60.pt')
    run(ap.parse_args())
