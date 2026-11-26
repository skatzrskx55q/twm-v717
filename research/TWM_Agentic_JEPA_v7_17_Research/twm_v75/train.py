"""Training only: all Boolean/numerical oracles isolated from inference modules."""
import argparse,json,random,time
from pathlib import Path
import torch
from torch.nn import functional as F
from .world import make_case,labels,TRAIN_TABLES,HELDOUT_TABLES
from .model import CompositionalRuleModel

def load(path):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    model=CompositionalRuleModel(ck['width']);model.load_state_dict(ck['model']);model.eval()
    return model

def train(seed,steps=1250,width=48,lr=.0015,out='checkpoints_v75',worlds=650):
    torch.set_num_threads(1);torch.manual_seed(seed);random.seed(seed);start=time.monotonic()
    rng=random.Random(seed+731)
    dataset=[]
    for k in range(worlds):
        c=make_case(seed*100000+k,domain=('rooms','factory','warehouse')[k%3],
                    n=(5,6,7)[k%3],depth=1 if k%4 else 2,amount=1+k%3,plant=(k%3!=0))
        dataset.append(labels(c))
    m=CompositionalRuleModel(width)
    opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=.00005)
    log=[]
    for step in range(steps):
        opt.zero_grad();aggregate=0.
        # Auxiliary generic table-selector supervision contains TRAINING-only
        # truth index. Heldout tables never appear in world or selector samples.
        a=torch.randint(0,2,(32,1)).float();b=torch.randint(0,2,(32,1)).float()
        ab=torch.cat((a,b,a*b,(1-a)*(1-b)),1)
        # Only train on allowed tables; supervision is index-independent of table.
        selected=[TRAIN_TABLES[rng.randrange(len(TRAIN_TABLES))] for _ in range(32)]
        tt=torch.tensor(selected)
        weights=m.gate_attention(ab)
        y_index=(a.long()*2+b.long()).flatten()
        loss_gate=F.cross_entropy(weights,y_index)
        prob=(weights.softmax(-1)*tt).sum(-1,keepdim=True)
        table_goal=tt.gather(1,y_index[:,None])
        loss_gate=loss_gate+.6*F.binary_cross_entropy(prob.clamp(1e-5,1-1e-5),table_goal)
        (loss_gate*.9).backward()
        for j in range(3):
            raw,num,expr,y,t,g=dataset[rng.randrange(len(dataset))]
            p,logic,legal=m.forward_components(raw,num,expr)
            # Rare positive candidate count ~1 per world. Reweight exact accept
            # to avoid trivial all-no-op solution; auxiliary truth and legality.
            w=1.+45.*y
            event_loss=(F.binary_cross_entropy(p.clamp(1e-6,1-1e-6),y,reduction='none')*w).sum()/w.sum()
            truth_loss=F.binary_cross_entropy(logic.clamp(1e-6,1-1e-6),t)
            legal_loss=F.binary_cross_entropy(legal.clamp(1e-6,1-1e-6),g)
            loss=(event_loss+.8*truth_loss+.6*legal_loss)/3.
            loss.backward();aggregate+=float(loss.detach())
        torch.nn.utils.clip_grad_norm_(m.parameters(),3.0);opt.step()
        if step%200==0 or step==steps-1:
            log.append(dict(step=step,mean_case_loss=round(aggregate/3,5),gate_loss=round(float(loss_gate.detach()),5)))
    path=Path(out);path.mkdir(exist_ok=True,parents=True)
    torch.save(dict(model=m.state_dict(),width=width,seed=seed,steps=steps,
                    train_tables=list(TRAIN_TABLES),heldout_tables=list(HELDOUT_TABLES),
                    train_depths=[1,2],train_roles=['actor','u','v']),path/f'checkpoint_{seed}.pt')
    (path/f'train_{seed}.json').write_text(json.dumps(dict(seed=seed,steps=steps,worlds=worlds,seconds=round(time.monotonic()-start,2),logs=log),indent=2))
    m.eval();return m

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--seed',type=int,default=751);a.add_argument('--steps',type=int,default=1250);a.add_argument('--worlds',type=int,default=650);a.add_argument('--out',default='checkpoints_v75');z=a.parse_args()
    train(z.seed,steps=z.steps,worlds=z.worlds,out=z.out)
