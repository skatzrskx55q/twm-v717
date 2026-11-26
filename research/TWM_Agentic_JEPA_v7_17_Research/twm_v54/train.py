"""Training + evaluation. Only this side imports reference teacher."""
import argparse
import json
import random
from pathlib import Path
import torch
from .scenarios import sample
from .teacher import reference_selected, reference_next
from .inference import encode, collate, predict
from .model import RelationalPointer
from .pretrain import train_fact_match


def batch_data(rows):
    qs = [encode(w,a) for w,a in rows]
    inputs = collate(qs)
    y = torch.zeros(inputs[-1].shape, dtype=torch.float32)
    for i, ((w,a), q) in enumerate(zip(rows,qs)):
        chosen = set(reference_selected(w,a))
        for j, ent in enumerate(q.entities):
            y[i,j] = float(ent in chosen)
    return inputs,y


def train(model, steps=420, batch=10, seed=54, lr=.003, freeze_match=False):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    if freeze_match:
        for p in model.fact_match.parameters():
            p.requires_grad_(False)
    opt = torch.optim.AdamW(filter(lambda p:p.requires_grad, model.parameters()),lr=lr)
    log=[]
    for step in range(steps):
        rows=[]
        for _ in range(batch):
            family=rng.choice(('keys','warehouse','arbitrary'))
            force = rng.choices([True,False,None],[4,2,4])[0]
            rows.append(sample(rng.randrange(1_000_000),family,
                               targets=rng.randint(3,8), force=force))
        data,labels=batch_data(rows)
        model.train()
        loss=model.loss(data,labels,pos_weight=6.)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step%40 == 0 or step==steps-1:
            log.append([step, round(float(loss.item()),5)])
    return log


@torch.no_grad()
def evaluate(model, *, start=2_000_000, count=160, targets=8, family='mixed',
             arity4=False, n_clauses=None):
    model.eval()
    exact=0; pointer_exact=0; change_count=0; change_exact=0
    tp=fp=fn=0
    for offset in range(count):
        w,a=sample(start+offset,family,targets=targets,arity4=arity4,n_clauses=n_clauses)
        expected=reference_next(w,a)
        selected=set(reference_selected(w,a))
        guess,log=predict(model,w,a)
        pred_selected=set(log['selected'])
        exact += guess.facts==expected.facts
        pointer_exact += pred_selected == selected
        if expected.facts!=w.facts:
            change_count+=1
            change_exact+=guess.facts==expected.facts
        tp+=len(pred_selected & selected)
        fp+=len(pred_selected - selected)
        fn+=len(selected - pred_selected)
    return dict(exact=exact,total=count, pointer_exact=pointer_exact,
                changes_exact=change_exact,changes_total=change_count,
                tp=tp, fp=fp, fn=fn, pointer_precision=round(tp/max(1,tp+fp),4),
                pointer_recall=round(tp/max(1,tp+fn),4))


def run(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    model=RelationalPointer(dim=args.dim)
    prelog=train_fact_match(model,seed=args.seed,steps=args.pretrain_steps) if args.pretrain_steps else []
    log=train(model,steps=args.steps,batch=args.batch,seed=args.seed, freeze_match=args.freeze_match)
    model.eval()
    tests={
        'in_distribution':evaluate(model,start=2_000_000,count=160,targets=6),
        'more_entities':evaluate(model,start=3_000_000,count=160,targets=12),
        'new_predicate_names':evaluate(model,start=4_000_000,count=160,targets=8,family='arbitrary'),
        'arity4_structural_shift':evaluate(model,start=5_000_000,count=160,targets=8,arity4=True),
        'longer_conjunctions':evaluate(model,start=6_000_000,count=160,targets=8,n_clauses=5),
    }
    save={'version':'v5.4','seed':args.seed,'steps':args.steps,'batch':args.batch,
          'config':{'dim':args.dim},'pretrain_steps':args.pretrain_steps,
          'freeze_match':args.freeze_match,'pretrain_trace':prelog,
          'trace':log,'evaluation':tests}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(save,ensure_ascii=False,indent=2)+'\n')
    Path(args.checkpoint).parent.mkdir(parents=True,exist_ok=True)
    torch.save({'config':{'dim':args.dim},'state_dict':model.state_dict(),
                'seed':args.seed,'steps':args.steps}, args.checkpoint)
    print(json.dumps(save,ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,default=54)
    p.add_argument('--steps',type=int,default=420)
    p.add_argument('--batch',type=int,default=10)
    p.add_argument('--dim',type=int,default=48)
    p.add_argument('--pretrain-steps',type=int,default=0)
    p.add_argument('--freeze-match',action='store_true')
    p.add_argument('--output',default='results_v54/seed54.json')
    p.add_argument('--checkpoint',default='checkpoints/v54_seed54.pt')
    run(p.parse_args())
