"""Teacher-supervised training restricted to v7.16 training module.

No held-out schedules used for training or choosing checkpoints. Each mined
first-error input is a correct learner-generated prefix. The state following
an erroneous prediction is never secretly replaced by teacher state.
"""
import random,time,json,argparse
from pathlib import Path
import torch
from torch.nn import functional as F
from twm_v77.world import reference_joint,write_joint
from twm_v711.dense_world import dense_template
from twm_v712.schedules import scheduled_world
from twm_v78.model import binary_masks
from .model import CounterfactualEffectCritic

TRAIN_SCHEDULES=('scrambled','crossmix','phase')

def record(model,world,kind):
    base,res,rel,x,prior,loc=model.features(world)
    gold=set(reference_joint(world))
    target=sum(1<<j for j,key in enumerate(loc) if key in gold)
    wrong=int(base.argmax().item())
    chosen=binary_masks(len(loc))[wrong]
    selection=tuple(loc[j] for j in range(len(loc)) if chosen[j]>.5)
    return ((base,res,rel,x,prior),target,wrong,kind,selection,tuple(sorted(gold)))

def collect(model,seed=8600000,episodes=75,length=45,hard=True):
    training=[];val_count=0;reasons={'omission':0,'extra':0,'both':0,'correct':0}
    for ep in range(episodes):
        rngseed=seed+ep*37
        schedule=TRAIN_SCHEDULES[ep%len(TRAIN_SCHEDULES)]
        template=dense_template(rngseed,'v716_train',1+(ep%3))
        state=template.state
        for t in range(length):
            w=scheduled_world(template,state,t,schedule)
            row=record(model,w,'anchor')
            goal=write_joint(w,row[5])[:2]
            proposed,yes,diag=write_joint(w,row[4])
            g=set(row[5]);p=set(row[4])
            if (proposed,yes)!=goal or diag['opposed_relations']:
                reasons['both' if g-p and p-g else 'omission' if g-p else 'extra']+=1
                if hard:training.append(row[:3]+('hard',)+row[4:])
                if not diag['invalid_numeric'] and hard:
                    # Learner's OWN state, no replacement with oracle.
                    next_w=scheduled_world(template,proposed,t+1,schedule)
                    training.append(record(model,next_w,'self_state'))
                break
            if t in (0,1) or t%9==0: training.append(row)
            state=proposed
        if not hard:reasons['correct']+=1
    return training,reasons

def exact(model,rows):
    with torch.no_grad():
        return sum(int(model.energies(*row[0]).argmax().item()==row[1]) for row in rows)

def fit(seed=861,parent_path='checkpoints_v715/checkpoint_851.pt',mode='hard',steps=180,
        episodes=90,out='checkpoints_v716',width=40):
    began=time.monotonic();torch.manual_seed(seed);torch.set_num_threads(1)
    model=CounterfactualEffectCritic(parent_path,width)
    train,reasons=collect(model,seed=seed*10000,episodes=episodes,hard=True)
    validation,v_reasons=collect(model,seed=seed*10000+190000,episodes=24,hard=True)
    anchors=[row for row in train if row[3]=='anchor']
    hards=[row for row in train if row[3]!='anchor']
    rng=random.Random(seed)
    opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=.00055,weight_decay=.00015)
    best_score=-1;best_weights={k:v.detach().clone() for k,v in model.state_dict().items()};logs=[]
    val_h=[x for x in validation if x[3]!='anchor'];val_a=[x for x in validation if x[3]=='anchor']
    for step in range(steps):
        model.train();opt.zero_grad();loss_sum=0
        for k in range(4):
            row=rng.choice(hards if mode=='hard' and hards and rng.random()<.72 else anchors)
            scores=model.energies(*row[0]);truth,old=row[1:3]
            loss=F.cross_entropy(scores[None,:],torch.tensor([truth]))
            if mode=='hard' and old!=truth and row[3]!='anchor':
                # Counterfactual margin explicitly distinguishes wrong proposal set
                # from complete correct proposal set; both labels training-only.
                loss=loss+.45*F.softplus(scores[old]-scores[truth]+.6)
            (loss/4).backward();loss_sum+=float(loss.detach())
        torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad),2)
        opt.step()
        if step%20==0 or step==steps-1:
            model.eval();vh=exact(model,val_h);va=exact(model,val_a)
            metric=vh+.15*va
            logs.append({'step':step,'valid_hard':vh,'hard_total':len(val_h),'valid_anchor':va,
                         'anchor_total':len(val_a),'loss':round(loss_sum/4,6)})
            if metric>best_score:
                best_score=metric
                best_weights={k:v.detach().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best_weights);model.eval()
    target=Path(out);target.mkdir(parents=True,exist_ok=True)
    path=target/f'checkpoint_{seed}.pt'
    torch.save({'model':model.state_dict(),'seed':seed,'parent_path':parent_path,
                'width':width,'mode':mode,'steps':steps},path)
    data={'seed':seed,'parent':parent_path,'mode':mode,'steps':steps,'episodes':episodes,
          'training_rows':len(train),'hard_rows':len(hards),'validation_rows':len(validation),
          'reasons':reasons,'validation_reasons':v_reasons,'logs':logs,'best_validation_metric':best_score,
          'seconds':round(time.monotonic()-began,2)}
    (target/f'train_{seed}.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    return model,data

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,default=861)
    ap.add_argument('--parent-path',default='checkpoints_v715/checkpoint_851.pt')
    ap.add_argument('--mode',choices=['hard','control'],default='hard')
    ap.add_argument('--steps',type=int,default=180);ap.add_argument('--episodes',type=int,default=90)
    args=ap.parse_args()
    _,out=fit(args.seed,args.parent_path,args.mode,args.steps,args.episodes)
    print(json.dumps({k:v for k,v in out.items() if k!='logs'},indent=2),flush=True)
