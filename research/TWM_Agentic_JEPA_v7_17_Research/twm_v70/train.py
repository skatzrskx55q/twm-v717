"""Synthetic atom-level supervision; world-level OOD uses independent generation."""
import argparse,json,random
from pathlib import Path
import torch
from torch.nn import functional as F
from .model import RuleEditor,label_for_bits

# Shared fully vectorized procedural raw-fact samples, not whole-world memorization.
def samples(batch, generator, min_conditions=1, max_conditions=3):
    # Differing atom presences/requirements; inactive positions are inert.
    present=torch.randint(0,2,(batch,4),generator=generator)
    required=torch.randint(0,2,(batch,4),generator=generator)
    count=torch.randint(min_conditions,max_conditions+1,(batch,),generator=generator)
    active=(torch.arange(4).unsqueeze(0)<count.unsqueeze(1))
    # Make 40% of rows deliberately satisfy all conditions to counter noop class dominance.
    planted=torch.rand(batch,generator=generator)<0.40
    present=torch.where(planted.unsqueeze(-1)&active,required,present)
    is_target=(torch.rand(batch,generator=generator)>0.13)
    polarity=(torch.rand(batch,generator=generator)>0.5)
    prior=(torch.rand(batch,generator=generator)>0.5)
    # Some labels are noop because the change was already present/absent;
    # model can still predict ADD/REMOVE as idempotent edit, exact world remains.
    condition=torch.stack((present,required),dim=-1).float()
    extra=torch.stack((polarity,is_target,prior),dim=-1).float()
    target=label_for_bits(present.bool(),required.bool(),active,is_target,polarity,prior)
    return condition,active.float(),extra,target

def run(seed=700,steps=1000,batch=512,device='cpu',out=None):
    torch.set_num_threads(min(4,torch.get_num_threads()))
    random.seed(seed);torch.manual_seed(seed)
    gen=torch.Generator().manual_seed(seed+333)
    model=RuleEditor().to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=0.001,weight_decay=1e-4)
    stats=[]
    for step in range(steps):
        model.train()
        x,m,e,y=samples(batch,gen)
        x,m,e,y=x.to(device),m.to(device),e.to(device),y.to(device)
        logits=model(x,m,e)
        loss=F.cross_entropy(logits,y,weight=torch.tensor([1.,1.6,1.6],device=device))
        opt.zero_grad();loss.backward();opt.step()
        if (step+1) % 100==0:
            with torch.no_grad(): accuracy=(logits.argmax(1)==y).float().mean().item()
            stats.append({'step':step+1,'loss':round(float(loss.detach()),6),'training_batch_accuracy':round(accuracy,5)})
    if out:
        target=Path(out);target.parent.mkdir(parents=True,exist_ok=True)
        torch.save({'state_dict':model.cpu().state_dict(),'seed':seed,'training_steps':steps,'description':'generic structured binary relation rule editor'},target)
        target.with_suffix('.json').write_text(json.dumps({'seed':seed,'training':stats},indent=2),encoding='utf8')
    return model,stats

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=700);p.add_argument('--steps',type=int,default=1000);p.add_argument('--out',default='checkpoints_v70/rule_editor_seed700.pt')
    a=p.parse_args();run(seed=a.seed,steps=a.steps,out=a.out)
