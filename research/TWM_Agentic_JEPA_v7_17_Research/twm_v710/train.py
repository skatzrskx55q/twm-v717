"""Training-only oracle labels for whole-set energy on both effect modalities."""
import json,random,time,argparse
from pathlib import Path
import torch
from torch.nn import functional as F
from twm_v77.world import make_case,SCENARIOS,reference_joint
from .model import JointConsistencyEnergy
from .parent import load_parent


def records(model,seed,count,domain,hard_fraction=.42):
    result=[]; npos=0; multi=0;reach=0
    hard_scenarios=('relation_conflict','resource_conflict','mixed')
    for i in range(count):
        scenario=hard_scenarios[i%3] if i<count*hard_fraction else SCENARIOS[i%len(SCENARIOS)]
        world=make_case(seed+i,scenario,n=7,laws=4,domain=domain)
        x,p,prior,res,rel,loc=model.features(world)
        target=set(reference_joint(world))
        code=sum(1<<i for i,item in enumerate(loc) if item in target)
        npos+=len(target);reach+=len(target.intersection(loc));multi+=int(len(target)>1)
        result.append((x,p,prior,res,rel,code))
    return result,dict(worlds=count,teacher_positive=npos,correct_candidates_retrieved=reach,multi_effect_worlds=multi)


def train(seed=801,steps=520,worlds=1800,lr=.002,parent_path='checkpoints_v79/checkpoint_791.pt',
          out='checkpoints_v710',relation_features=True):
    torch.set_num_threads(1);torch.manual_seed(seed);random.seed(seed)
    start=time.monotonic();rng=random.Random(seed*17)
    model=JointConsistencyEnergy(load_parent(parent_path),64,relation_features)
    tr,trdist=records(model,seed*100000,worlds,f'v710_train_{seed}')
    va,vadist=records(model,seed*100000+50000,280,f'v710_validation_{seed}')
    opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=lr,weight_decay=.0002)
    best=-1;weights=None;logs=[]
    for step in range(steps):
        model.train();opt.zero_grad()
        loss_value=0.
        for _ in range(12):
            x,p,prior,res,rel,y=tr[rng.randrange(len(tr))]
            loss=F.cross_entropy(model.energies(x,p,prior,res,rel)[None],torch.tensor([y]))
            (loss/12).backward();loss_value+=float(loss.detach())
        torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad),3.)
        opt.step()
        if step%40==0 or step==steps-1:
            model.eval()
            with torch.no_grad():
                right=sum(int(model.energies(x,p,prior,res,rel).argmax()==y) for x,p,prior,res,rel,y in va)
            logs.append(dict(step=step,validation_subset_exact=right,total=len(va),loss=round(loss_value/12,5)))
            if right>best:
                best=right;weights={k:v.detach().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(weights);model.eval()
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    torch.save(dict(model=model.state_dict(),parent_path=parent_path,width=64,
        relation_features=relation_features,seed=seed,steps=steps),out/f'checkpoint_{seed}.pt')
    result=dict(seed=seed,steps=steps,worlds=worlds,parent_path=parent_path,
        relation_features=relation_features,train_distribution=trdist,validation_distribution=vadist,
        best_validation_exact=best,log=logs,seconds=round(time.monotonic()-start,2))
    (out/f'train_{seed}.json').write_text(json.dumps(result,indent=2,ensure_ascii=False))
    return model,result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=801)
    p.add_argument('--steps',type=int,default=520);p.add_argument('--worlds',type=int,default=1800)
    p.add_argument('--parent-path',default='checkpoints_v79/checkpoint_791.pt')
    p.add_argument('--no-relations',action='store_true')
    a=p.parse_args()
    _,result=train(a.seed,a.steps,a.worlds,parent_path=a.parent_path,relation_features=not a.no_relations)
    print('best',result['best_validation_exact'],'seconds',result['seconds'])
