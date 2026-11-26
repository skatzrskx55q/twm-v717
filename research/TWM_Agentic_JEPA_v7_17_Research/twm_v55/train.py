"""Teacher is imported ONLY on training and evaluation side."""
import argparse
import json
from pathlib import Path
import random
import torch
from .model import JointTransition
from .inference import build_query,predict,rollout
from .scenarios import training_world
from twm_v54.teacher import reference_next,reference_selected
from twm_v54.world import validate,instantiate
from twm_v54.holdout import independent_world
from twm_v54.scenarios import eight_step_story


def make_labels(world,action,query):
    """Teacher-derived target labels exist ONLY in training/evaluation."""
    rule=validate(world,action)
    selected=reference_selected(world,action)
    y=torch.zeros((len(query.target_indices),query.effects),dtype=torch.long)
    for i,(tid,aid) in enumerate(zip(query.target_indices.tolist(),query.atom_indices.tolist())):
        target=query.targets[tid]
        atom=query.atoms[aid]
        if target not in selected:continue
        j=0
        for pattern in rule.additions:
            if atom not in world.facts and instantiate(pattern,rule,action,target)==atom:
                y[i,j]=1
            j+=1
        for pattern in rule.removals:
            if atom in world.facts and instantiate(pattern,rule,action,target)==atom:
                y[i,j]=2
            j+=1
    return y


def train(model,*,seed,steps,batch=5,lr=.002,freeze_pointer=True):
    torch.manual_seed(seed)
    rng=random.Random(seed)
    if freeze_pointer:
        for p in model.pointer.parameters(): p.requires_grad_(False)
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=lr)
    history=[]
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        losses=[]
        for _ in range(batch):
            force=rng.choices((True,False,None),weights=(4,2,4))[0]
            w,a=training_world(rng.randrange(0,1_000_000),force=force)
            q=build_query(w,a)
            y=make_labels(w,a,q)
            logits=model(q)
            loss=torch.nn.functional.cross_entropy(logits.reshape(-1,3),y.reshape(-1),weight=logits.new_tensor([1.,18.,18.]))
            losses.append(loss)
        loss=torch.stack(losses).mean()
        loss.backward()
        optimizer.step()
        if step%25==0 or step==steps-1:
            history.append((step,round(float(loss.detach()),5)))
    return history


@torch.no_grad()
def assess(model, generator, *,start=20_000_000,count=100):
    exact=changed=changed_correct=noop=noop_correct=tp=fp=fn=0
    avg_candidates=[]
    for seed in range(start,start+count):
        w,a=generator(seed)
        gold=reference_next(w,a)
        got,meta=predict(model,w,a)
        ok=int(got.facts==gold.facts)
        exact+=ok
        if gold.facts!=w.facts: changed+=1;changed_correct+=ok
        else:noop+=1;noop_correct+=ok
        target_edits=w.facts^gold.facts
        guessed_edits=w.facts^got.facts
        tp+=len(target_edits&guessed_edits)
        fp+=len(guessed_edits-target_edits)
        fn+=len(target_edits-guessed_edits)
        avg_candidates.append(meta['pair_count'])
    return {'exact':exact,'total':count,'change_exact':changed_correct,'changes':changed,
            'no_op_exact':noop_correct,'no_ops':noop,'edit_tp':tp,'edit_fp':fp,'edit_fn':fn,
            'mean_pairs':round(sum(avg_candidates)/count,1)}


@torch.no_grad()
def story(model):
    world,actions=eight_step_story()
    got=rollout(model,world,actions)
    gold=[]
    for a in actions:
        world=reference_next(world,a)
        gold.append(world)
    return {'correct_steps':sum(a.facts==b.facts for a,b in zip(got,gold)),
            'steps':len(actions),'all_exact':all(a.facts==b.facts for a,b in zip(got,gold))}


def run(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    model=JointTransition()
    ckpt=torch.load(args.pointer,weights_only=True,map_location='cpu')
    model.pointer.load_state_dict(ckpt['state_dict'])
    hist=train(model,seed=args.seed,steps=args.steps,batch=args.batch,freeze_pointer=args.freeze_pointer)
    model.eval()
    evals={
        'familiar':assess(model,training_world,start=21_000_000,count=args.eval_count),
        'unseen_repeated':assess(model,lambda s:independent_world(s,family='repeated'),start=23_000_000,count=args.eval_count),
        'unseen_four':assess(model,lambda s:independent_world(s,family='four'),start=25_000_000,count=args.eval_count),
        'unseen_single':assess(model,lambda s:independent_world(s,family='single'),start=27_000_000,count=args.eval_count),
        'eight_step_rollout':story(model)
    }
    res={'version':'v5.5 research','seed':args.seed,'steps':args.steps,'batch':args.batch,
         'pointer_source':str(args.pointer),'freeze_pointer':args.freeze_pointer,
         'training_trace':hist,'evaluation':evals}
    Path(args.output).parent.mkdir(exist_ok=True,parents=True)
    Path(args.output).write_text(json.dumps(res,ensure_ascii=False,indent=2)+'\n')
    Path(args.checkpoint).parent.mkdir(exist_ok=True,parents=True)
    torch.save({'state_dict':model.state_dict(),'config':{'dim':model.dim},'seed':args.seed},args.checkpoint)
    print(json.dumps(res,ensure_ascii=False,indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--seed',type=int,default=57)
    ap.add_argument('--steps',type=int,default=200)
    ap.add_argument('--batch',type=int,default=5)
    ap.add_argument('--eval-count',type=int,default=60)
    ap.add_argument('--freeze-pointer',action='store_true',default=True)
    ap.add_argument('--pointer',default='checkpoints/v54_seed55_pretrained.pt')
    ap.add_argument('--output',default='results_v55/seed57.json')
    ap.add_argument('--checkpoint',default='checkpoints/v55_seed57.pt')
    run(ap.parse_args())
