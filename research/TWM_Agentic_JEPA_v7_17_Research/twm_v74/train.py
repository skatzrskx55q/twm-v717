"""Train learned law-role grounding and transition scorer from random weights.

Reference targets and atomic-membership labels are computed only here. Neither
is imported by the network forward or prediction code.
"""
import argparse,json,random,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from twm_v72.world import world_dataset,atom,reference_pair
from twm_v73.world import encode_graph,graph_targets
from .model import LearnedGroundingEditor,CoupledGroundingEditor

def load(path):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    model=(CoupledGroundingEditor if ck.get('coupled') else LearnedGroundingEditor)(ck['width'],ck['role_temperature'])
    model.load_state_dict(ck['model']);model.eval()
    return model

def supervision(c):
    graph=encode_graph(c)
    labels=graph_targets(c)
    entities=c.state.entities;n=len(entities)
    membership=torch.zeros(n,n,4,dtype=torch.float32)
    for k,cl in enumerate(c.law.clauses):
        for i,u in enumerate(entities):
            for j,v in enumerate(entities):
                membership[i,j,k]=float(atom(cl,c.actor,u,v) in c.state.facts)
    return graph,labels,membership

def make_data(seed,per_domain=180,domains=('rooms','factory','warehouse')):
    data=[]
    for idx,domain in enumerate(domains):
        cases=world_dataset(seed*100+idx*37,per_domain,domain,n=6+idx%2*2,max_amount=3)
        data.extend(supervision(c) for c in cases)
    return data

def train(seed,out='checkpoints_v74',steps=1100,per_domain=200,width=96,aux_weight=2.,lr=.001,role_temperature=.18,positive_weight=65.,coupled=False):
    torch.set_num_threads(1);torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    started=time.monotonic(); data=make_data(seed,per_domain)
    model=(CoupledGroundingEditor if coupled else LearnedGroundingEditor)(width,role_temperature=role_temperature);optimizer=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=1e-4)
    rng=np.random.default_rng(seed*11+3); logs=[]
    # Half batches deliberately contain a positive candidate; this loss
    # weights rare true effects while preserving no-op and negative outcomes.
    for step in range(steps):
        optimizer.zero_grad();acc=0.;exact=0
        for ix in rng.integers(len(data),size=4):
            graph,y,membership=data[int(ix)]
            heads,measured=model.forward_graph(graph,return_literals=True)
            n=y.shape[0]
            pair_mask=~torch.eye(n,dtype=torch.bool)
            weights=1.+positive_weight*y[...,0].float()
            l=sum((F.cross_entropy(h[pair_mask],y[...,k][pair_mask],reduction='none')*weights[pair_mask]).sum()/weights[pair_mask].sum() for k,h in enumerate(heads))
            atom_loss=F.binary_cross_entropy(measured[pair_mask],membership[pair_mask],reduction='none')
            atom_loss=(atom_loss*graph.clause_mask.view(1,4)).sum()/((n*(n-1))*graph.clause_mask.sum())
            loss=(l+aux_weight*atom_loss)/4
            loss.backward()
            acc+=float(loss.detach())
            exact+=int(all(torch.equal(h.argmax(-1)[pair_mask],y[...,k][pair_mask]) for k,h in enumerate(heads)))
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
        optimizer.step()
        if step%100==0 or step==steps-1:
            logs.append({'step':step,'batch_total_loss':round(acc,6),'worlds_exact':exact,'selector':model.role_selector.weight.detach().tolist()})
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    checkpoint=out/f'checkpoint_{seed}.pt'
    torch.save({'model':model.state_dict(),'width':width,'role_temperature':model.role_temperature,
                'seed':seed,'steps':steps,'per_domain':per_domain,'aux_weight':aux_weight,'positive_weight':positive_weight,'coupled':coupled},checkpoint)
    record={'seed':seed,'steps':steps,'per_domain':per_domain,'worlds':len(data),'scratch':True,
            'train_domains':list(('rooms','factory','warehouse')),'train_amounts':[1,2,3],
            'auxiliary_membership_labels_train_only':True,'role_temperature':role_temperature,'positive_weight':positive_weight,'coupled':coupled,'time_seconds':round(time.monotonic()-started,1),
            'log':logs}
    (out/f'train_{seed}.json').write_text(json.dumps(record,indent=2))
    return model

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=741);p.add_argument('--steps',type=int,default=1100)
    p.add_argument('--per-domain',type=int,default=200);p.add_argument('--out',default='checkpoints_v74')
    a=p.parse_args();train(a.seed,a.out,steps=a.steps,per_domain=a.per_domain)

def hard_negative_finetune(parent,seed=745,steps=650,per_domain=110,out='checkpoints_v74',lr=.00018):
    """Training-only error replay. Heldout evaluation seeds are NOT included."""
    torch.set_num_threads(1)
    torch.manual_seed(seed);rng=np.random.default_rng(seed*110)
    model=load(parent);data=make_data(seed,per_domain)
    wrong=[]
    model.eval()
    with torch.no_grad():
        for ix,(graph,y,_) in enumerate(data):
            pred=model.predict_graph(graph)
            mask=~torch.eye(len(y),dtype=torch.bool)
            if not torch.equal(pred[mask],y[mask]):wrong.append(ix)
    if len(wrong)<5:raise RuntimeError('Insufficient independently mined training errors')
    optimizer=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=1e-4)
    start=time.monotonic();history=[]
    for step in range(steps):
        model.train();optimizer.zero_grad();loss_total=0.
        indices=[int(rng.choice(wrong)) if z<3 else int(rng.integers(len(data))) for z in range(4)]
        for ix in indices:
            graph,y,membership=data[ix]
            heads,measured=model.forward_graph(graph,return_literals=True)
            n=len(y);mask=~torch.eye(n,dtype=torch.bool)
            positive=y[...,0].float()
            reject_softmax=heads[0].detach().softmax(-1)[...,1]
            weights=1.+22.*positive+9.*(1.-positive)*reject_softmax
            l=sum((F.cross_entropy(h[mask],y[...,k][mask],reduction='none')*weights[mask]).sum()/weights[mask].sum() for k,h in enumerate(heads))
            atom_loss=F.binary_cross_entropy(measured[mask],membership[mask],reduction='none')
            atom_loss=(atom_loss*graph.clause_mask.view(1,4)).sum()/((n*(n-1))*graph.clause_mask.sum())
            loss=(l+1.5*atom_loss)/4.
            loss.backward();loss_total+=float(loss.detach())
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.);optimizer.step()
        if step%100==0 or step==steps-1:history.append({'step':step,'batch_total_loss':round(loss_total,5)})
    o=Path(out);o.mkdir(parents=True,exist_ok=True)
    torch.save({'model':model.state_dict(),'width':model.width,'role_temperature':model.role_temperature,
                'seed':seed,'steps':steps,'parent_checkpoint':str(parent),'hard_negative_training_only':True},o/f'checkpoint_{seed}.pt')
    (o/f'train_{seed}.json').write_text(json.dumps({'seed':seed,'steps':steps,'parent_checkpoint':str(parent),'training_worlds':len(data),
                 'mined_errors':len(wrong),'mining_training_only':True,'seconds':round(time.monotonic()-start,2),'history':history},indent=2))
    return model
