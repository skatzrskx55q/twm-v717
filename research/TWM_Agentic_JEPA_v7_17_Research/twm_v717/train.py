"""Training-only supervised labels; never imported by model or inference."""
import json,random,time,argparse
from pathlib import Path
import torch
from torch.nn import functional as F
from twm_v77.world import reference_joint,write_joint
from twm_v711.dense_world import dense_template
from twm_v712.schedules import scheduled_world
from .model import EffectDependencyEnergy

SCHEDULES=('standard','scrambled','crossmix','phase')

def extract(model,world,category='anchor'):
    base,node,edge,loc=model.features(world)
    truth=set(reference_joint(world))
    label=sum(1<<k for k,key in enumerate(loc) if key in truth)
    old=int(base.argmax().item())
    return ((base,node,edge),label,old,category)

def collect(model,seed,episodes=50,length=40):
    anchors=[];hard=[];counts={'episodes':episodes,'errors':0,'omissions':0,'extras':0,'invalid_numeric':0}
    for ep in range(episodes):
        sched=SCHEDULES[ep%len(SCHEDULES)]
        template=dense_template(seed+ep*43,'v717_train',1+ep%3)
        state=template.state
        for tick in range(length):
            w=scheduled_world(template,state,tick,sched)
            row=extract(model,w)
            predicted=model.selection(w)
            truth=reference_joint(w)
            nxt,accepted,diag=write_joint(w,predicted)
            gold=write_joint(w,truth)[:2]
            if (nxt,accepted)!=gold or diag['opposed_relations']:
                counts['errors']+=1
                counts['omissions']+=int(bool(set(truth)-set(predicted)))
                counts['extras']+=int(bool(set(predicted)-set(truth)))
                counts['invalid_numeric']+=int(bool(diag['invalid_numeric']))
                hard.append((row[0],row[1],row[2],'hard'))
                if not diag['invalid_numeric']:
                    # Teacher labels the *predicted* state rather than resetting it.
                    nw=scheduled_world(template,nxt,tick+1,sched)
                    hard.append(extract(model,nw,'self_state'))
                break
            if tick<2 or tick%9==0:anchors.append(row)
            state=nxt
    return anchors,hard,counts

def exact(model,rows):
    with torch.no_grad():return sum(int(model.energies(*r[0]).argmax()==r[1]) for r in rows)

def fit(seed=871,parent_path='checkpoints_v711/checkpoint_811.pt',use_edges=True,
        steps=125,episodes=50,width=32,preserve=0.,out='checkpoints_v717'):
    t0=time.monotonic();torch.set_num_threads(1);torch.manual_seed(seed)
    model=EffectDependencyEnergy(parent_path,width,use_edges)
    anchors,hard,stats=collect(model,seed*11001,episodes)
    val_a,val_h,val_stats=collect(model,seed*11001+90000,max(10,episodes//4),30)
    rng=random.Random(seed)
    opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=.0006,weight_decay=.0001)
    best=-1;best_state={k:v.clone().detach() for k,v in model.state_dict().items()};logs=[]
    for step in range(steps):
        opt.zero_grad();model.train();loss_total=0
        for _ in range(4):
            row=rng.choice(hard if hard and rng.random()<.62 else anchors)
            score=model.energies(*row[0]);target=row[1]
            loss=F.cross_entropy(score[None,:],torch.tensor([target]))
            if preserve and row[3]=='anchor':
                # Training-time preservation target: the frozen predecessor's
                # predictive distribution, NOT a hard inference-time fallback.
                probs=torch.softmax(row[0][0].detach()/1.5,dim=0)
                loss=loss+preserve*F.kl_div(torch.log_softmax(score/1.5,dim=0),
                                             probs,reduction='sum')*2.25
            if row[3]=='hard' and row[2]!=target:
                loss=loss+.2*F.softplus(score[row[2]]-score[target]+.4)
            (loss/4).backward();loss_total+=float(loss.detach())
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],2)
        opt.step()
        if step%20==0 or step==steps-1:
            model.eval();vhard=exact(model,val_h);vanchor=exact(model,val_a)
            value=vhard+(1.0 if preserve else .2)*vanchor
            logs.append({'step':step,'hard':vhard,'hard_n':len(val_h),'anchor':vanchor,
                         'anchor_n':len(val_a),'loss':round(loss_total/4,5)})
            if value>best:
                best=value;best_state={k:v.clone().detach() for k,v in model.state_dict().items()}
    model.load_state_dict(best_state);model.eval()
    dest=Path(out);dest.mkdir(parents=True,exist_ok=True)
    torch.save({'model':model.state_dict(),'seed':seed,'parent_path':parent_path,
                'width':width,'use_edges':bool(use_edges),'steps':steps},dest/f'checkpoint_{seed}.pt')
    report={'seed':seed,'parent_path':parent_path,'use_edges':use_edges,
            'steps':steps,'episodes':episodes,'preserve':preserve,'training_anchor':len(anchors),
            'training_hard':len(hard),'collection':stats,'validation':val_stats,
            'log':logs,'elapsed_seconds':round(time.monotonic()-t0,2)}
    (dest/f'train_{seed}.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    return model,report

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,default=871)
    ap.add_argument('--parent-path',default='checkpoints_v711/checkpoint_811.pt')
    ap.add_argument('--no-edges',action='store_true');ap.add_argument('--steps',type=int,default=125)
    ap.add_argument('--episodes',type=int,default=50);ap.add_argument('--preserve',type=float,default=0.)
    a=ap.parse_args();_,r=fit(a.seed,a.parent_path,not a.no_edges,a.steps,a.episodes,preserve=a.preserve)
    print(json.dumps({k:v for k,v in r.items() if k!='log'},ensure_ascii=False),flush=True)
