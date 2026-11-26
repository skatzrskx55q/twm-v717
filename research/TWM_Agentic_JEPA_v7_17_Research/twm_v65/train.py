"""Train a neural relation head with paired counterfactual laws.

Only training and development use the reference oracle. The v6.3 neural
runtime stays unchanged. No symbolic relation transitions run at inference.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from twm_v63.evaluate import load,exact_world
from twm_v63.inference import predict
from twm_v63.train import make_cases,pack
from twm_v63.world import PREDICATES
from .scenarios import contrastive_cases


def relation_score(model,cases):
    exact=relation_exact=0
    failure_types={'missing_owns':0,'extra_owns':0,'missing_links':0,'extra_links':0,
                   'missing_nearby':0,'extra_nearby':0}
    for w,a,law,t,_ in cases:
        p=predict(model,w,a,law)
        relation_exact+=int(all(getattr(p,k)==getattr(t,k) for k in PREDICATES))
        exact+=int(exact_world(p,t))
        for k in PREDICATES:
            failure_types['missing_'+k]+=len(getattr(t,k)-getattr(p,k))
            failure_types['extra_'+k]+=len(getattr(p,k)-getattr(t,k))
    return {'full_exact':exact,'relation_exact':relation_exact,'n':len(cases),
            'relation_fact_errors':failure_types}


def train(seed=651,parent='checkpoints_v64/joint_onpolicy_seed641.pt',
          base_worlds=1100,ordinary_worlds=700,epochs=4,
          output='checkpoints_v65',paired=True):
    torch.set_num_threads(1);torch.manual_seed(seed)
    start=time.time()
    model=load(parent)
    # Ablation: similarly sized but unpaired randomly sampled ordinary worlds.
    if paired:
        cases=contrastive_cases(seed+910000,base_worlds)
    else:
        cases=make_cases(seed+910000,base_worlds*4,nlo=5,nhi=12)
    cases+=make_cases(seed+920000,ordinary_worlds,nlo=5,nhi=12)
    dev_contrast=contrastive_cases(seed+930000,50,nlo=5,nhi=12)
    dev_regular=make_cases(seed+940000,100,nlo=5,nhi=12)
    for p in model.numeric.parameters():p.requires_grad_(False)
    opt=torch.optim.AdamW(model.edge_head.parameters(),lr=0.00022,weight_decay=0.00002)
    rng=np.random.default_rng(seed+9)
    history=[];best=-1e20
    Path(output).mkdir(parents=True,exist_ok=True)
    name=f'joint_relcontrast_seed{seed}.pt'
    for epoch in range(epochs):
        model.train();order=rng.permutation(len(cases));loss_total=0.;batches=0
        for start_i in range(0,len(order),40):
            batch=[cases[int(i)] for i in order[start_i:start_i+40]]
            x,_,idx,extra,labels,_,_=pack(batch,seed+950000+epoch*10000+start_i)
            logits=model.edge_logits(x,idx,extra)
            loss=F.cross_entropy(logits,labels,weight=torch.tensor([2.,9.,9.]))
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.edge_head.parameters(),3.)
            opt.step();loss_total+=loss.item();batches+=1
        model.eval()
        with torch.no_grad():
            c=relation_score(model,dev_contrast)
            r=relation_score(model,dev_regular)
        rec={'epoch':epoch+1,'dev_contrast':c,'dev_regular':r,
             'mean_loss':round(loss_total/max(1,batches),6)}
        history.append(rec);print('v65',seed,'epoch',epoch+1,
            'contrast',c['full_exact'],'/',c['n'],
            'regular',r['full_exact'],'/',r['n'],flush=True)
        metric=c['full_exact']+2*r['full_exact']+0.001*(c['relation_exact']+r['relation_exact'])
        if metric>best:
            best=metric
            torch.save({'state_dict':model.state_dict(),'width':model.width,
                        'seed':seed,'epoch':epoch+1,'paired_contrastive':paired,
                        'parent':parent,'training_examples':len(cases),
                        'architecture':'JointTransition unchanged; fine-tuned neural edge_head'},
                       str(Path(output)/name))
    result={'seed':seed,'parent':parent,'paired':paired,
        'worlds_base':base_worlds,'ordinary_worlds':ordinary_worlds,'epochs':epochs,
        'history':history,'elapsed_s':round(time.time()-start,2),
        'reserved_holdout_seeds':'>= 970000; never used in training or checkpoint selection'}
    (Path(output)/f'train_seed{seed}.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,default=651)
    p.add_argument('--parent',default='checkpoints_v64/joint_onpolicy_seed641.pt')
    p.add_argument('--base-worlds',type=int,default=1100)
    p.add_argument('--ordinary-worlds',type=int,default=700)
    p.add_argument('--epochs',type=int,default=4)
    p.add_argument('--unpaired',action='store_true')
    x=p.parse_args()
    train(x.seed,x.parent,x.base_worlds,x.ordinary_worlds,x.epochs,paired=not x.unpaired)
