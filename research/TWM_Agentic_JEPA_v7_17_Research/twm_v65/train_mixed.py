"""Second v6.5 hypothesis: on-policy states plus paired relational laws.

Teacher operates only in dataset collection and training labels. During an
actual world prediction the unchanged neural model computes every transition.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from twm_v63.evaluate import load,exact_world,rollout
from twm_v63.inference import predict
from twm_v63.train import make_cases,pack
from twm_v64.onpolicy import collect
from .scenarios import contrastive_cases


def train(seed=654,parent='checkpoints_v65/joint_relcontrast_seed651.pt',
          pair_worlds=400,model_states=600,ordinary=400,epochs=3,
          output='checkpoints_v65'):
    torch.manual_seed(seed);torch.set_num_threads(1)
    start=time.time();model=load(parent)
    own, own_stats=collect(model,seed=seed+910000,target=model_states,positive_sampling=True)
    counterfactual=contrastive_cases(seed+920000,pair_worlds)
    cases=own+counterfactual+make_cases(seed+930000,ordinary,5,12)
    dev_reg=make_cases(seed+940000,75,5,12)
    dev_own, dev_stats=collect(model,seed=seed+950000,target=75,positive_sampling=True)
    dev_pair=contrastive_cases(seed+955000,35)
    for p in model.parameters():p.requires_grad_(False)
    for p in model.edge_head.parameters():p.requires_grad_(True)
    for p in model.numeric.outcome_head.parameters():p.requires_grad_(True)
    opt=torch.optim.AdamW([
        {'params':model.edge_head.parameters(),'lr':0.00012},
        {'params':model.numeric.outcome_head.parameters(),'lr':0.000025}
    ],weight_decay=0.00002)
    Path(output).mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(seed+3);history=[];best=-1e20
    for epoch in range(epochs):
        model.train();order=rng.permutation(len(cases));running=0.;batches=0
        for start_i in range(0,len(order),40):
            batch=[cases[int(i)] for i in order[start_i:start_i+40]]
            x,y,idx,extra,labels,event_idx,events=pack(batch,seed+960000+epoch*10000+start_i)
            pred_rel=model.edge_logits(x,idx,extra)
            gate=model.event_logits(x[event_idx])
            loss=F.cross_entropy(pred_rel,labels,weight=torch.tensor([2.,9.,9.]))
            loss=loss+0.65*F.cross_entropy(gate,events)
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(list(model.edge_head.parameters())+
                list(model.numeric.outcome_head.parameters()),3.)
            opt.step();running+=loss.item();batches+=1
        model.eval()
        with torch.no_grad():
            ordinary_ok=sum(exact_world(predict(model,w,a,l),t) for w,a,l,t,_ in dev_reg)
            pair_ok=sum(exact_world(predict(model,w,a,l),t) for w,a,l,t,_ in dev_pair)
            own_ok=sum(exact_world(predict(model,w,a,l),t) for w,a,l,t,_ in dev_own)
            trajectories=[rollout(model,seed=962001+i,length=45) for i in range(4)]
        steps=sum(x['exact_steps'] for x in trajectories)
        full=sum(x['steps_run']==45 and x['exact_steps']==45 for x in trajectories)
        rec={'epoch':epoch+1,'dev_ordinary':ordinary_ok,'dev_pair':pair_ok,
             'dev_own':own_ok,'dev_rollout_exact_steps':steps,'dev_rollout_full':full,
             'train_loss':round(running/max(1,batches),6)}
        history.append(rec)
        print('MIX',seed,rec,flush=True)
        # Selection criterion fixed before held-out evaluation; rollout weighted.
        metric=ordinary_ok+pair_ok+own_ok+steps/3.+full*15.
        if metric>best:
            best=metric
            torch.save({'state_dict':model.state_dict(),'width':model.width,'seed':seed,
                'epoch':epoch+1,'parent':parent,'paired_worlds':pair_worlds,
                'model_visited_states':model_states,
                'strategy':'neural joint event/edge fine tune on paired laws and model states'},
                str(Path(output)/f'joint_mixed_seed{seed}.pt'))
    report={'seed':seed,'parent':parent,'model_states':model_states,
        'paired_base_worlds':pair_worlds,'ordinary':ordinary,
        'epochs':epochs,'own_collection':own_stats,'dev_collection':dev_stats,
        'history':history,'elapsed_s':round(time.time()-start,2),
        'reserved_fresh_audit':'990000+ (never in training, dev, model selection)'}
    (Path(output)/f'train_seed{seed}.json').write_text(json.dumps(report,indent=2))
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,default=654)
    p.add_argument('--parent',default='checkpoints_v65/joint_relcontrast_seed651.pt')
    p.add_argument('--pair-worlds',type=int,default=400)
    p.add_argument('--model-states',type=int,default=600)
    p.add_argument('--ordinary',type=int,default=400)
    p.add_argument('--epochs',type=int,default=3)
    a=p.parse_args()
    train(a.seed,a.parent,a.pair_worlds,a.model_states,a.ordinary,a.epochs)
