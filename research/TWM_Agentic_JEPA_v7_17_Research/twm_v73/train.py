"""Train object message correction to a *frozen* v7.2 graph-compatible base.

Reference targets are used only here. A no-message ablation uses exactly the
same graph encoder and loss, so improvements are not due solely to more steps.
"""
import argparse, json, random, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from twm_v72.world import world_dataset
from twm_v72.train import load as load_v72
from .model import ObjectGraphEditor
from .world import encode_graph, graph_targets

class NoMessageEditor(ObjectGraphEditor):
    def object_context(self,g):
        # Keeps entity stock/capacity features, removes all relational messages.
        h=self.node_embed(g.nodes)
        no_message=torch.zeros_like(h)
        h=self.messages(torch.cat((h,no_message,no_message),dim=-1))
        return h[1:]

def load(path):
    ckpt=torch.load(path,map_location='cpu',weights_only=True)
    klass=NoMessageEditor if ckpt.get('ablation') else ObjectGraphEditor
    m=klass(ckpt['width'],ckpt['context_width'])
    m.load_state_dict(ckpt['model']);m.eval();return m

def build_train_data(seed,per_domain=160):
    raw=[]
    for i,domain in enumerate(('rooms','factory','warehouse')):
        raw+=world_dataset(seed*10000+i*77,per_domain,domain,n=6+2*(i%2),max_amount=3)
    return [(encode_graph(c),graph_targets(c)) for c in raw]

def loss_one(logits,targets,lambda_kl=.06,teacher=None):
    n=targets.shape[0]
    mask=(~torch.eye(n,dtype=torch.bool))
    positive=targets[...,0]==1
    losses=[]
    for k,out in enumerate(logits):
        yy=targets[...,k]
        values=F.cross_entropy(out[mask],yy[mask],reduction='none')
        weight=torch.where(positive[mask],torch.tensor(14.,device=values.device),torch.tensor(1.,device=values.device))
        losses.append((values*weight).sum()/weight.sum())
    return sum(losses)

def train(seed,out,base_path='checkpoints_v72/checkpoint_722.pt',steps=480,per_domain=160,ablation=False,lr=.0007,scratch=False):
    torch.set_num_threads(1);torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    start=time.time()
    data=build_train_data(seed,per_domain)
    model=(NoMessageEditor if ablation else ObjectGraphEditor)()
    if not scratch:
        model.load_base(load_v72(base_path))
        for param in model.base.parameters():param.requires_grad_(False)
    model.train()
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=lr,weight_decay=1e-4)
    rng=np.random.default_rng(seed*101)
    log=[]
    for step in range(steps):
        opt.zero_grad();total=None
        for idx in rng.integers(len(data),size=3):
            graph,labels=data[int(idx)]
            outs=model.forward_graph(graph)
            loss=loss_one(outs,labels)/3.
            loss.backward()
            total=loss.item() if total is None else total+loss.item()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],2.)
        opt.step()
        if step%60==0 or step==steps-1:
            log.append({'step':step,'loss':round(total,5)})
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    torch.save({'model':model.state_dict(),'width':80,'context_width':32,'base':str(base_path),'seed':seed,'ablation':ablation,
                'steps':steps,'per_domain':per_domain,'scratch':scratch},out/f'checkpoint_{seed}.pt')
    record={'seed':seed,'parent':str(base_path),'steps':steps,'ablation':ablation,
            'per_domain':per_domain,'scratch':scratch,'train_worlds':len(data),'domains':['rooms','factory','warehouse'],
            'training_amounts':[1,2,3],'seconds':round(time.time()-start,2),'loss':log}
    (out/f'train_{seed}.json').write_text(json.dumps(record,indent=2))
    model.eval()
    return model

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--seed',type=int,default=731);a.add_argument('--steps',type=int,default=480)
    a.add_argument('--out',default='checkpoints_v73');a.add_argument('--per-domain',type=int,default=160)
    a.add_argument('--base',default='checkpoints_v72/checkpoint_722.pt');a.add_argument('--ablation',action='store_true');a.add_argument('--scratch',action='store_true')
    q=a.parse_args();train(q.seed,q.out,q.base,q.steps,q.per_domain,q.ablation,scratch=q.scratch)
