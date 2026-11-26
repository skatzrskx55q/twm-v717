"""TWM v6.9: truncated differentiable world-state rollouts (experimental).

This module uses the reference teacher ONLY when constructing training/validation
labels. The runtime predictor remains twm_v63.inference.predict unchanged.

Two strictly matched arms: teacher_forced (no temporal gradient) and bptt (ST
neural state updates, later losses backpropagate into earlier edge decisions).
No symbolic transition, teacher state substitution or constraint clamp in inference.
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from twm_v61.scenarios import sample
from twm_v61.world import NumericAction, NumericLaw, OPS, MAX_STOCK, MAX_AMOUNT, read_features
from twm_v63.world import JointLaw, REL_MODES, PREDICATES
from twm_v63.teacher import reference_next
from twm_v63.inference import pair_arrays, predict
from twm_v63.evaluate import load, exact_world


def make_episodes(seed, count, horizon=4):
    rng=np.random.default_rng(seed)
    episodes=[]
    for _ in range(count):
        start,_,_=sample(rng,5,9,1,5)
        current=start; turns=[]
        for step in range(horizon):
            want=bool(rng.random()<0.7)
            best=None
            for attempt in range(30):
                actor, src, dst=(int(v) for v in rng.choice(len(start.stocks),3,replace=False))
                act=NumericAction(actor,src,dst,int(rng.integers(1,6)),str(rng.choice(OPS)))
                law=JointLaw(NumericLaw(bool(rng.random()<.27),bool(rng.random()<.15),bool(rng.random()<.15)),str(rng.choice(REL_MODES)))
                gold,event=reference_next(current,act,law)
                best=act,law,gold,bool(event)
                if (gold!=current)==want: break
            a,l,g,e=best
            turns.append((current,a,l,g,e))
            current=g
        episodes.append((start,turns))
    return episodes


def dense_relations(world):
    n=len(world.stocks)
    values=torch.zeros((3,n,n),dtype=torch.float32)
    for p,name in enumerate(PREDICATES):
        for i,j in getattr(world,name): values[p,i,j]=1.
    return values


def one_hot_st(logits):
    soft=logits.softmax(dim=-1)
    hard=F.one_hot(logits.argmax(dim=-1),num_classes=logits.shape[-1]).to(soft.dtype)
    return hard + soft - soft.detach()


def rolled_step(model, stock, rel, capacity, template, action, law):
    """Differentiable neural transition with hard-forward/soft-backward choices.

    No reference effects or legality checks. Candidate addresses use all n²
    pairs for the three predicates; no rule-specific effect selection.
    """
    n=len(stock)
    # Template encodes static action/role/law metadata. Dynamic state values
    # are replaced with neural stock/relation tensors without detach().
    x=torch.from_numpy(read_features(template,action,law.numeric)).clone()
    x[:,0]=stock/MAX_STOCK
    x[:,2]=stock[action.source]/MAX_STOCK
    x[:,4]=stock[action.destination]/MAX_STOCK
    x[:,10]=rel[0,action.actor,action.source]
    x[:,11]=rel[1,action.source,action.destination]
    x[:,12]=rel[2,action.actor,action.destination]
    x[:,19]=rel[0,action.source,action.actor]
    x[:,20]=rel[1,action.destination,action.source]
    x[:,21]=rel[2,action.destination,action.actor]
    signs, mag=model.numeric_outputs(x)
    event_logits=model.event_logits(x[action.actor:action.actor+1])
    event=one_hot_st(event_logits)[0,1]
    sign_probs=one_hot_st(signs)
    sign=-sign_probs[:,0]+sign_probs[:,2]
    magnitude=mag.round().detach()+mag-mag.detach()  # forward identical to round()
    next_stock=stock+event*sign*magnitude

    idx,extra,_=pair_arrays(template,action,law)
    ii=torch.from_numpy(idx)
    features=torch.from_numpy(extra).clone()
    flat=rel.reshape(-1)
    features[:,0]=flat
    logits=model.edge_logits(x,ii,features)
    decisions=one_hot_st(logits)
    add=decisions[:,1].reshape(3,n,n)
    remove=decisions[:,2].reshape(3,n,n)
    next_rel=rel*(1-event*remove)+(1-rel)*event*add
    return next_stock,next_rel,(signs,mag,event_logits,logits)


def loss_episode(model, episode, bptt=True):
    start,turns=episode
    stocks=torch.tensor(start.stocks,dtype=torch.float32)
    rel=dense_relations(start)
    loss=torch.zeros((),dtype=torch.float32)
    diagnostics={'step_losses':[]}
    for before,a,l,gold,event in turns:
        if not bptt:
            stocks=torch.tensor(before.stocks,dtype=torch.float32)
            rel=dense_relations(before)
        ns,nr,(signs,mag,event_logits,edge_logits)=rolled_step(model,stocks,rel,start.capacities,before,a,l)
        y=torch.tensor(gold.stocks,dtype=torch.float32)
        gold_rel=dense_relations(gold)
        delta=torch.tensor(gold.stocks,dtype=torch.float32)-torch.tensor(before.stocks,dtype=torch.float32)
        sign_labels=delta.sign().long()+1
        before_rel=dense_relations(before)
        edge_labels=torch.zeros_like(gold_rel,dtype=torch.long)
        edge_labels[(before_rel<0.5)&(gold_rel>0.5)]=1
        edge_labels[(before_rel>0.5)&(gold_rel<0.5)]=2
        gate_target=torch.tensor([int(event)],dtype=torch.long)
        # Local supervised heads + full-state sequential loss. The sequential
        # term propagates through all previous predicted states for bptt=True.
        head=(0.4*F.cross_entropy(signs,sign_labels,weight=torch.tensor([4.,1.,4.]))
              +0.20*F.smooth_l1_loss(mag,delta.abs())
              +0.65*F.cross_entropy(event_logits,gate_target)
              +1.1*F.cross_entropy(edge_logits,edge_labels.flatten(),weight=torch.tensor([1.,6.,6.])))
        full=0.35*F.smooth_l1_loss(ns,y)+0.55*F.mse_loss(nr,gold_rel)
        loss=loss+head+full
        diagnostics['step_losses'].append(float((head+full).detach()))
        stocks,rel=ns,nr
    return loss/len(turns), diagnostics


@torch.no_grad()
def dev_score(model, episodes):
    model.eval(); exact_steps=0; complete=0; total=0; invalid=0
    for start,turns in episodes:
        state=start; all_correct=True
        for before,a,l,gold,_ in turns:
            total+=1
            # Fully discrete inference; the same public inference path as v6.5.
            try: state=predict(model,state,a,l)
            except ValueError:
                all_correct=False;invalid+=1;break
            good=exact_world(state,gold)
            exact_steps+=int(good);all_correct &= good
            if any(s<0 or s>c for s,c in zip(state.stocks,state.capacities)):
                invalid+=1;all_correct=False;break
        complete+=int(all_correct)
    return dict(full_episodes=complete,episodes=len(episodes),exact_steps=exact_steps,
                attempted_steps=total,invalid=invalid)


def run(seed=691, parent='checkpoints_v65/joint_mixed_seed654.pt',
        arm='bptt',episodes=140,epochs=2,horizon=4,lr=0.000025,
        output='checkpoints_v69'):
    assert arm in ('bptt','teacher_forced')
    torch.set_num_threads(1);torch.manual_seed(seed)
    start=time.time();Path(output).mkdir(parents=True,exist_ok=True)
    model=load(parent)
    # Avoid overwriting the well-tested pretrained stock arithmetic.
    for par in model.parameters():par.requires_grad_(False)
    for par in model.edge_head.parameters():par.requires_grad_(True)
    for par in model.numeric.outcome_head.parameters():par.requires_grad_(True)
    params=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=lr,weight_decay=0.00001)
    train=make_episodes(seed+690000,episodes,horizon)
    dev=make_episodes(seed+760000,20,horizon)
    hist=[];best=-1e20
    out=Path(output)/f'{arm}_seed{seed}.pt'
    base=dev_score(model,dev)
    for epoch in range(epochs):
        model.train();rng=np.random.default_rng(seed+epoch*29)
        running=0.;count=0
        for episode_index in rng.permutation(len(train)):
            loss,_=loss_episode(model,train[int(episode_index)],bptt=(arm=='bptt'))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,3.)
            opt.step();running+=float(loss.detach());count+=1
        dev_res=dev_score(model,dev)
        score=dev_res['exact_steps'] + 4*dev_res['full_episodes'] -3*dev_res['invalid']
        row={'epoch':epoch+1,'train_mean_loss':running/max(1,count),'dev':dev_res}
        hist.append(row)
        print(arm,seed,row,flush=True)
        if score>best:
            best=score
            torch.save({'state_dict':model.state_dict(),'width':model.width,
                'seed':seed,'parent':parent,'arm':arm,'epoch':epoch+1,
                'horizon':horizon,'training_episodes':episodes,
                'training':'teacher-only labels; ST neural BPTT' if arm=='bptt' else 'matched teacher-forced one-step control'},out)
    result={'seed':seed,'arm':arm,'parent':parent,'horizon':horizon,
      'train_episodes':episodes,'epochs':epochs,'lr':lr,
      'training_seed':seed+690000,'development_seed':seed+760000,
      'reserved_audit_seed_min':3100000,'dev_initial':base,'history':hist,
      'elapsed_seconds':round(time.time()-start,2),'checkpoint':str(out)}
    (Path(output)/f'{arm}_seed{seed}.json').write_text(json.dumps(result,indent=2))
    return result

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--seed',type=int,default=691)
    ap.add_argument('--parent',default='checkpoints_v65/joint_mixed_seed654.pt')
    ap.add_argument('--arm',choices=['bptt','teacher_forced'],default='bptt')
    ap.add_argument('--episodes',type=int,default=140)
    ap.add_argument('--epochs',type=int,default=2)
    ap.add_argument('--horizon',type=int,default=4)
    args=ap.parse_args()
    run(args.seed,args.parent,args.arm,args.episodes,args.epochs,args.horizon)
