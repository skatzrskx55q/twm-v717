"""Supervised training-only relation signature matching. CPU reproducible."""
import argparse,json,random
from pathlib import Path
import torch
from torch.nn import functional as F
from .data import renamed_task
from .model import RelationCorrespondenceNet,signatures,pair_features,DIM

def train(seed=49011,steps=850,output='checkpoints/twm_v49_relation.pt',width=64):
    torch.set_num_threads(1);torch.manual_seed(seed);rng=random.Random(seed)
    net=RelationCorrespondenceNet(width)
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.0003)
    history=[]
    modes=['cycle','diamond','shortcuts','decoy_cycle','target_clutter',
           'hybrid','homogeneous','homogeneous_cycle','homogeneous_diamond','shared_reuse',
           'broken_cycle','ambiguous_cycle']
    for step in range(steps):
        mode=modes[rng.randrange(len(modes))];depth=rng.choice((2,3,4,5,6,8,10,12))
        task=renamed_task(rng,mode,depth=depth,arity=rng.choice((2,3,4)))
        ss=signatures(task.demo.before,task.demo.action)
        tt=signatures(task.target,task.action)
        pairs=[];ys=[]
        for sk,sv in ss.items():
            for tk,tv in tt.items():
                if sk[1]!=tk[1]:continue
                pairs.append(pair_features(sv,tv));ys.append(float(task.true_predicate_map.get(sk)==tk))
        if not pairs:continue
        x=torch.stack(pairs);y=torch.tensor(ys)
        logit=net(x)
        # Class balanced, prevent huge off-path relation pool from hiding errors.
        n_pos=float(y.sum().item());n_neg=float(len(y)-n_pos)
        weight=torch.where(y>0.5,n_neg/max(n_pos,1.),torch.ones_like(y))
        loss=F.binary_cross_entropy_with_logits(logit,y,weight=weight)
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),3.)
        opt.step()
        if step%100==0 or step==steps-1:history.append({'step':step+1,'loss':round(float(loss.detach()),5),'pos':int(n_pos)})
    path=Path(output);path.parent.mkdir(parents=True,exist_ok=True)
    torch.save({'version':'twm_v49','features':DIM,'hidden':width,'state_dict':net.state_dict()},path)
    info={'seed':seed,'steps':steps,'training_depths':[2,3,4,5,6,8,10,12],
          'training_arities':[2,3,4],'train_modes':modes,'history':history,
          'note':'True name mapping used only as supervised labels; no target identity provided at inference'}
    path.with_suffix(path.suffix+'.train.json').write_text(json.dumps(info,indent=2),encoding='utf8')
    return info

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=850)
    p.add_argument('--seed',type=int,default=49011);p.add_argument('--out',default='checkpoints/twm_v49_relation.pt')
    x=p.parse_args();print(json.dumps(train(x.seed,x.steps,x.out),indent=2))
