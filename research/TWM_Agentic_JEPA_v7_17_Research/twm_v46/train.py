"""Train graph alignment and per-edit gates on generated supervised examples."""
import argparse,json,random,time
from pathlib import Path
import torch
from torch.nn import functional as F
from .model import AnalogicalGraphTransition
from .data import sample_task


def loss_on_task(model,task):
    out=model(task.demo,task.target,task.action)
    y=torch.tensor([float(atom in task.causal_edits and task.mode=='valid') for atom,_ in out['edits']],device=out['scores'].device)
    gate=F.binary_cross_entropy_with_logits(out['gate'],y)
    ptr=out['scores'].sum()*0
    n=0
    for i,(atom,sign) in enumerate(out['edits']):
        if atom not in task.causal_edits or task.mode!='valid':continue
        for a,row in zip(atom.args,out['pointers'][i]):
            # Training-only correspondence label; not present at inference.
            want=out['target_entities'].index(task.source_to_target[a])
            ptr=ptr+F.cross_entropy(row[None],torch.tensor([want],device=row.device))
            n+=1
    return gate+.45*ptr/max(1,n)


def train(steps=800,seed=46011,out='checkpoints/twm_v46_graph.pt',verbose=True):
    rng=random.Random(seed); torch.manual_seed(seed)
    model=AnalogicalGraphTransition(hops=9,hidden=40)
    opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.0001)
    trace=[];tic=time.time()
    for it in range(steps):
        depth=rng.choice([1,2,3,4])
        t=sample_task(rng,depth=depth,arity=rng.choice([2,3]),distractors=rng.randint(2,5),noise_edits=True,
                      effects=rng.choice([1,2]), mode='broken' if rng.random()<.18 else 'valid')
        opt.zero_grad(set_to_none=True)
        loss=loss_on_task(model,t)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
        opt.step()
        if (it+1)%100==0:
            trace.append({'step':it+1,'loss':round(float(loss.detach()),5)})
            if verbose:print(trace[-1],flush=True)
    dest=Path(out);dest.parent.mkdir(parents=True,exist_ok=True)
    torch.save({'version':'twm_v46','hops':model.hops,'hidden':40,'state_dict':model.state_dict(),'seed':seed,'steps':steps},dest)
    info={'training_steps':steps,'seed':seed,'seconds':round(time.time()-tic,2),'trace':trace,
          'train_depths':[1,2,3,4],'train_arities':[2,3],
          'statement':'training labels: synthetic source/target entity mapping and causal effect tags; no oracle at inference'}
    dest.with_suffix(dest.suffix+'.train.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf8')
    return model,info


def load(path):
    w=torch.load(path,map_location='cpu',weights_only=True)
    assert w['version']=='twm_v46'
    m=AnalogicalGraphTransition(hops=w['hops'],hidden=w['hidden'])
    m.load_state_dict(w['state_dict']);m.eval();return m

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--steps',type=int,default=800)
    a.add_argument('--seed',type=int,default=46011);a.add_argument('--out',default='checkpoints/twm_v46_graph.pt')
    z=a.parse_args();train(z.steps,z.seed,z.out)
