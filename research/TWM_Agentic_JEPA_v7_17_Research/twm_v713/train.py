"""Train law-graph subset energy. Reference code restricted to train/eval.

Action schedules are generated independently of the simulated or predicted
state. On-policy replay uses raw (possibly wrong) neural next states and stops
if numerically invalid rather than silently repairing them.
"""
import argparse,random,json,time
from pathlib import Path
import torch
from torch.nn import functional as F
from twm_v77.world import reference_joint,reference_transition
from twm_v711.dense_world import dense_template
from twm_v711.inference import diagnose as baseline_diagnose
from twm_v712.schedules import scheduled_world,TRAIN_SCHEDULES
from .model import LawInteractionEnergy

def record(model,world):
    base,res,rel,x,p,prior,loc=model.features(world)
    target=set(reference_joint(world))
    label=sum(1<<i for i,location in enumerate(loc) if location in target)
    return (base,res,rel,x,p,prior,label)

def collect(model,seed,episodes=16,length=22,schedules=TRAIN_SCHEDULES,onpolicy=False,amounts=(1,2,3)):
    rows=[];report={'episodes':episodes,'rows':0,'teacher_changes':0,'invalid_model_stops':0,'onpolicy':onpolicy,'schedules':list(schedules)}
    for ep in range(episodes):
        template=dense_template(seed+ep,'v713_train',amount=amounts[(ep//len(schedules))%len(amounts)])
        state=template.state; sched=schedules[ep%len(schedules)]
        for tick in range(length):
            w=scheduled_world(template,state,tick,sched)
            next_state,yes=reference_transition(w)
            rows.append(record(model,w))
            report['teacher_changes']+=int(state!=next_state)
            if onpolicy:
                predicted,_,diag=baseline_diagnose(model.backbone,w)
                if diag['invalid_numeric']:
                    report['invalid_model_stops']+=1;break
                state=predicted
            else:state=next_state
    report['rows']=len(rows)
    return rows,report

def exact(model,rows):
    with torch.no_grad():
        return sum(int(int(model.energies(*row[:6]).argmax())==row[6]) for row in rows)

def train(seed=831,graph=True,steps=230,episodes=20,length=22,lr=.0012,
          parent_path='checkpoints_v711/checkpoint_811.pt',out='checkpoints_v713'):
    t0=time.monotonic();torch.set_num_threads(1);torch.manual_seed(seed);random.seed(seed)
    model=LawInteractionEnergy(parent_path,graph=graph)
    main,s1=collect(model,seed*4000,episodes,length)
    self_rows,s2=collect(model,seed*4000+1300,max(6,episodes//3),length,onpolicy=True)
    train_rows=main+self_rows
    val_regular,_=collect(model,seed*4000+50000,5,16,('standard','phase'))
    val_mixed,_=collect(model,seed*4000+59000,5,16,('scrambled','crossmix'))
    rng=random.Random(seed*11)
    params=[x for x in model.parameters() if x.requires_grad]
    opt=torch.optim.AdamW(params,lr=lr,weight_decay=.0002)
    logs=[];best=-1;weights=None
    for step in range(steps):
        model.train();opt.zero_grad();loss_sum=0.
        for _ in range(8):
            row=train_rows[rng.randrange(len(train_rows))]
            scores=model.energies(*row[:6]);label=row[6]
            loss=F.cross_entropy(scores.unsqueeze(0),torch.tensor([label]))
            (loss/8).backward();loss_sum+=float(loss.detach())
        torch.nn.utils.clip_grad_norm_(params,4.0);opt.step()
        if step%30==0 or step==steps-1:
            model.eval();a=exact(model,val_regular);b=exact(model,val_mixed)
            logs.append({'step':step,'regular':a,'regular_total':len(val_regular),
                         'mixed':b,'mixed_total':len(val_mixed),'loss':round(loss_sum/8,5)})
            quality=a*.5+b
            if quality>best:
                best=quality;weights={k:v.detach().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(weights);model.eval()
    Path(out).mkdir(exist_ok=True,parents=True)
    torch.save({'model':model.state_dict(),'parent_path':parent_path,'width':model.width,
         'graph':bool(graph),'seed':seed,'steps':steps},Path(out)/f'checkpoint_{seed}.pt')
    result={'seed':seed,'graph':graph,'parent_path':parent_path,'steps':steps,'episodes':episodes,
         'train_cases':len(train_rows),'training':s1,'self_rollout':s2,'validation':logs,
         'best_validation_score':best,'seconds':round(time.monotonic()-t0,2)}
    (Path(out)/f'train_{seed}.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    return model,result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=831)
    p.add_argument('--steps',type=int,default=230);p.add_argument('--episodes',type=int,default=20)
    p.add_argument('--length',type=int,default=22);p.add_argument('--no-graph',action='store_true')
    p.add_argument('--parent-path',default='checkpoints_v711/checkpoint_811.pt')
    a=p.parse_args();_,r=train(a.seed,not a.no_graph,a.steps,a.episodes,a.length,parent_path=a.parent_path)
    print('trained',r['seed'],'graph',r['graph'],'time',r['seconds'],'best',r['best_validation_score'],flush=True)
