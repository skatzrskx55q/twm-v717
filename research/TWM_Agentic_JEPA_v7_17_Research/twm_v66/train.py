"""Joint neural consistency experiment, v6.6.

All oracle access is restricted to training samples and development labels.
Inference imports remain unchanged from twm_v63.inference: there is no stock
clamping, repair or semantic rule evaluation at prediction time.
"""
from dataclasses import replace
from pathlib import Path
import argparse, json, time
import numpy as np
import torch
import torch.nn.functional as F
from twm_v61.scenarios import sample
from twm_v61.world import NumericLaw, NumericWorld, OPS
from twm_v63.world import JointLaw, REL_MODES
from twm_v63.teacher import reference_next
from twm_v63.evaluate import load,exact_world,rollout
from twm_v63.inference import predict
from twm_v63.train import make_cases,pack
from twm_v64.onpolicy import collect
from twm_v65.scenarios import contrastive_cases


def boundary_cases(seed,count):
    """Gold-labelled near-boundary scenarios; no preconditions/effects in inference.

    Force exactly enough source resource or destination room (positive), or
    exactly one unit less (negative). All examples labeled by reference oracle.
    """
    rng=np.random.default_rng(seed); cases=[]; stats={'positive':0,'negative':0,'changed':0}
    for k in range(count):
        w,a,nlaw=sample(rng,5,13,1,5,desired=True,rare_names=True)
        own,links,near=set(w.owns),set(w.links),set(w.nearby)
        own.add((a.actor,a.source));links.add((a.source,a.destination));near.add((a.actor,a.destination))
        w=replace(w,owns=frozenset(own),links=frozenset(links),nearby=frozenset(near))
        # Conditions requiring those relations are now satisfiable.
        q=list(w.stocks)
        neg=(k%2==1)
        if a.op in ('transfer','consume'):
            q[a.source]=a.amount-(1 if neg and k%4==1 else 0)
        if a.op in ('transfer','produce'):
            free=a.amount-(1 if neg and k%4==3 else 0)
            q[a.destination]=w.capacities[a.destination]-free
        w=replace(w,stocks=tuple(q))
        l=JointLaw(nlaw,str(rng.choice(REL_MODES)))
        t,event=reference_next(w,a,l)
        cases.append((w,a,l,t,event))
        stats['positive']+=int(event);stats['negative']+=int(not event)
        stats['changed']+=int(t!=w)
    return cases,stats


def train(seed=661,parent='checkpoints_v65/joint_mixed_seed654.pt',model_states=650,
          boundary=450,ordinary=430,paired=260,epochs=3,control=False,
          physical_weight=0.22,freeze_arithmetic=False,distill=0.,output='checkpoints_v66'):
    torch.set_num_threads(1);torch.manual_seed(seed)
    t0=time.perf_counter();model=load(parent)
    anchor=load(parent) if distill>0 else None
    if anchor is not None:
        for par in anchor.parameters():par.requires_grad_(False)
    rng=np.random.default_rng(seed+19)
    # Comparable baseline sees ordinary teacher states instead of model states.
    if control:
        visited=make_cases(seed+1230000,model_states,7,11)
        stats={'control':'same number of oracle states, no neural rollout'}
    else:
        visited,stats=collect(model,seed=seed+1230000,target=model_states,
                              horizon=30,positive_sampling=True)
    hard,hard_stats=boundary_cases(seed+1240000,boundary)
    cases=visited+hard+contrastive_cases(seed+1250000,paired)+make_cases(seed+1260000,ordinary,5,13)
    dev=make_cases(seed+1270000,100,5,13)
    dev_hard,_=boundary_cases(seed+1280000,70)
    if freeze_arithmetic:
        for module in (model.numeric.slot_encoder,model.numeric.sign_head,model.numeric.magnitude_head):
            for parameter in module.parameters():parameter.requires_grad_(False)
    opt=torch.optim.AdamW([
        {'params':model.numeric.slot_encoder.parameters(),'lr':0.000018},
        {'params':model.numeric.sign_head.parameters(),'lr':0.00004},
        {'params':model.numeric.magnitude_head.parameters(),'lr':0.000025},
        {'params':model.numeric.outcome_head.parameters(),'lr':0.000045},
        {'params':model.edge_head.parameters(),'lr':0.000065},
    ],weight_decay=0.000015)
    Path(output).mkdir(parents=True,exist_ok=True)
    history=[];best=-1e10
    for epoch in range(epochs):
        order=rng.permutation(len(cases)); running=0.;batches=0
        model.train()
        for i in range(0,len(order),32):
            batch=[cases[int(j)] for j in order[i:i+32]]
            X,Y,I,E,L,EI,EV=pack(batch,seed+1290000+epoch*10000+i)
            sign,mag=model.numeric_outputs(X)
            gate=model.event_logits(X[EI]);edges=model.edge_logits(X,I,E)
            loss=0.50*F.cross_entropy(sign,torch.sign(Y).long()+1,
                                      weight=torch.tensor([7.,1.,7.]))
            nonzero=Y!=0
            if nonzero.any():loss=loss+0.07*F.smooth_l1_loss(mag[nonzero],Y[nonzero].abs())
            loss=loss+0.75*F.cross_entropy(gate,EV)
            loss=loss+1.6*F.cross_entropy(edges,L,weight=torch.tensor([1.,8.,8.]))
            # Differentiable *training-only* safety regularizer. No clipping or
            # symbolic checks are used in inference. Stock/capacity are read
            # from raw state features and this loss shapes neural outputs.
            distribution=torch.softmax(sign,dim=-1)
            expected_delta=(distribution[:,2]-distribution[:,0])*mag
            predicted=X[:,0]*12.+expected_delta
            capacity=X[:,1]*12.
            physical=F.relu(-predicted).square().mean()+F.relu(predicted-capacity).square().mean()
            loss=loss+physical_weight*physical
            if anchor is not None:
                with torch.no_grad():
                    ta,tm=anchor.numeric_outputs(X)
                    tg=anchor.event_logits(X[EI]);te=anchor.edge_logits(X,I,E)
                penalty=(F.kl_div(F.log_softmax(sign,dim=-1),ta.softmax(-1),reduction='batchmean')
                         +F.kl_div(F.log_softmax(gate,dim=-1),tg.softmax(-1),reduction='batchmean')
                         +F.kl_div(F.log_softmax(edges,dim=-1),te.softmax(-1),reduction='batchmean')
                         +0.1*F.smooth_l1_loss(mag,tm))
                loss=loss+distill*penalty
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
            opt.step();running+=float(loss.item());batches+=1
        model.eval()
        with torch.no_grad():
            ordinary_ok=sum(exact_world(predict(model,w,a,l),t) for w,a,l,t,_ in dev)
            hard_ok=sum(exact_world(predict(model,w,a,l),t) for w,a,l,t,_ in dev_hard)
            chain=[rollout(model,seed=seed+1296000+i,length=60) for i in range(5)]
        steps=sum(r['exact_steps'] for r in chain)
        full=sum(r['steps_run']==60 and r['exact_steps']==60 for r in chain)
        invalid=sum(r['halted_at_step'] is not None for r in chain)
        rec={'epoch':epoch+1,'loss':round(running/max(batches,1),5),
             'ordinary':ordinary_ok,'boundary':hard_ok,'rollout_steps':steps,
             'rollout_full':full,'rollout_invalid':invalid}
        print('v66',seed,'control',control,rec,flush=True);history.append(rec)
        metric=ordinary_ok+hard_ok+steps/4+full*10-invalid*8
        if metric>best:
            best=metric
            variant=('control' if control else 'onpolicy')+('_frozen' if freeze_arithmetic else '')+('_distill' if distill else '')
            path=Path(output)/f'joint_{variant}_seed{seed}.pt' 
            torch.save({'state_dict':model.state_dict(),'width':model.width,
                'seed':seed,'epoch':epoch+1,'parent':parent,
                'curriculum':'boundary + paired laws + '+('oracle-states' if control else 'on-policy states'),
                'training_only_soft_physical_penalty':physical_weight,'freeze_arithmetic':freeze_arithmetic,'distill':distill,'distill':distill},path)
    result={'seed':seed,'control':control,'parent':parent,'cases':len(cases),
            'model_states':model_states,'boundary':boundary,'ordinary':ordinary,
            'paired_base_worlds':paired,'epochs':epochs,'physical_weight':physical_weight,'freeze_arithmetic':freeze_arithmetic,'distill':distill,
            'visited_stats':stats,'boundary_stats':hard_stats,'history':history,
            'seconds':round(time.perf_counter()-t0,2),
            'reserved_holdout_seeds':'1800000+; no final holdout used for training/selection'}
    (Path(output)/f'train_seed{seed}.json').write_text(json.dumps(result,indent=2,ensure_ascii=False))
    return result

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--seed',type=int,default=661)
    ap.add_argument('--parent',default='checkpoints_v65/joint_mixed_seed654.pt')
    ap.add_argument('--model-states',type=int,default=650)
    ap.add_argument('--boundary',type=int,default=450)
    ap.add_argument('--ordinary',type=int,default=430)
    ap.add_argument('--paired',type=int,default=260)
    ap.add_argument('--epochs',type=int,default=3)
    ap.add_argument('--control',action='store_true')
    ap.add_argument('--freeze-arithmetic',action='store_true')
    ap.add_argument('--distill',type=float,default=0.)
    ap.add_argument('--physical-weight',type=float,default=0.22)
    a=ap.parse_args()
    train(a.seed,a.parent,a.model_states,a.boundary,a.ordinary,a.paired,a.epochs,a.control,a.physical_weight,a.freeze_arithmetic,a.distill)
