"""Fine-tune v6.3 using teacher labels at states independently predicted by model."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from twm_v63.train import make_cases,pack
from twm_v63.evaluate import load,exact_world
from twm_v63.inference import predict
from .onpolicy import collect


def train(seed=641,base='checkpoints_v63/joint_rollout_seed92.pt',collected=1000,
          ordinary=700,epochs=3,folder='checkpoints_v64'):
    start=time.time();torch.set_num_threads(1);torch.manual_seed(seed)
    model=load(base)
    # Freeze seed-specific sampling: experiment repetitions independently recreate cases.
    own,own_stats=collect(model,seed=seed+710000,target=collected,positive_sampling=True)
    original=make_cases(seed+720000,ordinary,nlo=5,nhi=12)
    combined=own+original
    # Development validation is disjoint from every test suite below (>= 770000).
    dev=make_cases(seed+730000,90,nlo=5,nhi=12)
    dev_own,dev_stats=collect(model,seed=seed+740000,target=80,positive_sampling=True)
    optimizer=torch.optim.AdamW([
        {'params':model.numeric.parameters(),'lr':0.000009},
        {'params':model.edge_head.parameters(),'lr':0.00013}],weight_decay=0.00001)
    rng=np.random.default_rng(seed+20000); history=[]; best=-1
    Path(folder).mkdir(parents=True,exist_ok=True)
    for epoch in range(epochs):
        model.train();order=rng.permutation(len(combined));total_loss=0.;batches=0
        for start_index in range(0,len(order),36):
            batch=[combined[int(i)] for i in order[start_index:start_index+36]]
            x,y,idx,extra,labels,event_idx,events=pack(batch,seed+epoch*30000+start_index)
            signs,mag=model.numeric_outputs(x)
            gate=model.event_logits(x[event_idx]);edge=model.edge_logits(x,idx,extra)
            loss=F.cross_entropy(signs,torch.sign(y).long()+1,weight=torch.tensor([8.,1.,8.]))
            mask=y!=0
            if mask.any():loss=loss+0.15*F.smooth_l1_loss(mag[mask],y[mask].abs())
            loss=loss+1.1*F.cross_entropy(gate,events)+2.0*F.cross_entropy(edge,labels,weight=torch.tensor([1.,7.,7.]))
            optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),4.0)
            optimizer.step()
            total_loss+=float(loss.item());batches+=1
        model.eval()
        with torch.no_grad():
            r1=sum(int(exact_world(predict(model,w,a,l),t)) for w,a,l,t,_ in dev)
            r2=sum(int(exact_world(predict(model,w,a,l),t)) for w,a,l,t,_ in dev_own)
        record={'epoch':epoch+1,'dev_ordinary_exact':r1,'dev_onpolicy_exact':r2,
                'mean_training_loss':round(total_loss/batches,6)}
        history.append(record);print('v64',seed,record,flush=True)
        metric=r1+r2
        if metric>best:
            best=metric
            torch.save({'state_dict':model.state_dict(),'width':model.width,'seed':seed,
                        'epoch':epoch+1,'base':base,'onpolicy_training_states':collected,
                        'strategy':'teacher_labels_on_model_visited_states; no runtime oracle'},
                       f'{folder}/joint_onpolicy_seed{seed}.pt')
    result={'seed':seed,'parent':base,'collected':collected,'ordinary':ordinary,'epochs':epochs,
            'collection_stats':own_stats,'dev_collection_stats':dev_stats,
            'history':history,'elapsed_s':round(time.time()-start,2),
            'audit_seeds_reserved':'>=770000, not used in training or checkpoint selection'}
    (Path(folder)/f'train_seed{seed}.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    return result

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,default=641)
    ap.add_argument('--collected',type=int,default=1000)
    ap.add_argument('--ordinary',type=int,default=700)
    ap.add_argument('--epochs',type=int,default=3)
    args=ap.parse_args();train(args.seed,collected=args.collected,ordinary=args.ordinary,epochs=args.epochs)
