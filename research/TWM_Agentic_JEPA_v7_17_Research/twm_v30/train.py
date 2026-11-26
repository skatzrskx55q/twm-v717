"""CPU learning; never imported by inference. Oracle is confined to data.py."""
from __future__ import annotations
import argparse,json,random,time
from pathlib import Path
import torch
from torch.nn import functional as F
from twm_v30.data import make_dataset
from twm_v30.model import RuleConditionedTransition,example_features,collate
from twm.schema import World, Rule
from twm.oracle import step


def annotate(t):
    f=example_features(t.world,t.action)
    f['valid_label']=float(t.valid)
    f['edits_label']=[0 if (atom in t.world.facts)==(atom in t.truth.facts)
                      else (1 if atom in t.truth.facts else 2) for atom in f['candidates']]
    if not set(t.truth.facts).issubset(set(f['candidates'])):
        raise RuntimeError('Oracle introduced unrepresented effect')
    return f


def _pair_targets(batch,mask):
    x,vmask=batch
    # Self-supervision for exact fact identity; positive pair iff predicate,
    # arity and each active argument are equal. No oracle state is used here.
    labels=(x[...,0]>.5)&(x[...,1]>.5)
    for j in range(4):
        labels=labels & ((x[...,2+2*j]<.5)|(x[...,3+2*j]>.5))
    return labels.float(),vmask


def train(checkpoint='checkpoints/twm_v30_rules.pt',results='results_v30/train.json',
          seed=30001,groups=600,epochs=16,dim=32,batch_size=64):
    torch.set_num_threads(min(torch.get_num_threads(),4))
    torch.manual_seed(seed)
    rng=random.Random(seed)
    training=[annotate(t) for t in make_dataset(seed,groups,'train')]
    validation=[annotate(t) for t in make_dataset(seed+111111,160,'train')]
    # Include the structurally special cases rather than hardcode their
    # semantics in the inference function. Original rules are not applied here.
    from twm_v30.data import make_dataset as generate
    for target,seed_extra,n in ((training,seed+800000,groups//3),
                                (validation,seed+811111,48)):
        for i,t in enumerate(generate(seed_extra,n//2,'train')):
            if i%2==0:  # action with no declared rule
                w=World(t.world.entities,t.world.facts,{})
            else:  # a declared unconditional rule, with explicit effects
                original=t.world.rules[t.action.name]
                new_rule=Rule(original.action,original.params,tuple(),
                              original.additions,original.removals)
                w=World(t.world.entities,t.world.facts,{t.action.name:new_rule})
            truth,valid=step(w,t.action)
            from twm_v30.data import Trial
            target.append(annotate(Trial(w,t.action,truth,valid,t.group,'missing_or_unconditional')))
    model=RuleConditionedTransition(dim=dim)
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=0.0001)
    history=[];start=time.time()
    for epoch in range(epochs):
        model.train();order=list(range(len(training)));rng.shuffle(order)
        total=0.;nb=0
        for offset in range(0,len(order),batch_size):
            examples=[training[i] for i in order[offset:offset+batch_size]]
            b=collate(examples)
            out=model(b)
            valid=torch.tensor([e['valid_label'] for e in examples])
            vl=F.binary_cross_entropy_with_logits(out['validity'],valid)
            edits=torch.full(b['candidate_mask'].shape,-100,dtype=torch.long)
            for i,e in enumerate(examples):
                edits[i,:len(e['edits_label'])]=torch.tensor(e['edits_label'])
            dl=F.cross_entropy(out['edit_logits'].reshape(-1,3),edits.reshape(-1),
                               ignore_index=-100,weight=torch.tensor([.4,2.,2.]))
            ml=[]
            # Explicit matchedness self-supervision reduces reliance on the
            # data distribution, but is a syntactic inductive bias.
            for name in ('conds','additions','removals','present'):
                features,mask=b[name]
                if not mask.any():continue
                labels,_=_pair_targets(b[name],mask)
                logits=model.matcher(features).squeeze(-1)
                ml.append(F.binary_cross_entropy_with_logits(logits[mask],labels[mask],
                                                              pos_weight=torch.tensor(8.)))
            m=torch.stack(ml).mean()
            loss=vl+dl+.15*m
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.0);opt.step()
            total+=loss.item();nb+=1
        model.eval()
        correct=0;vc=0;editcorrect=0
        with torch.no_grad():
            for off in range(0,len(validation),batch_size):
                ex=validation[off:off+batch_size]
                out=model(collate(ex))
                decisions=(out['validity'].sigmoid()>.5).tolist()
                edits=out['edit_logits'].argmax(-1).tolist()
                for i,e in enumerate(ex):
                    v=bool(e['valid_label']);pv=decisions[i]
                    vc+=int(v==pv)
                    predicted=edits[i][:len(e['edits_label'])] if pv else [0]*len(e['edits_label'])
                    correct+=int(pv==v and predicted==e['edits_label'])
                    editcorrect+=int(predicted==e['edits_label'])
        n=len(validation)
        history.append(dict(epoch=epoch+1,train_loss=round(total/nb,5),
                            val_full_accuracy=round(correct/n,5),
                            val_valid_accuracy=round(vc/n,5),
                            val_edits_accuracy=round(editcorrect/n,5)))
        if epoch%4==0 or epoch==epochs-1:
            print(f"epoch {epoch+1:02d}: loss={total/nb:.3f} val_exact={correct}/{n} valid={vc}/{n}",flush=True)
    path=Path(checkpoint);path.parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(format='twm_v30_rule_conditioned_v1',dim=dim,
                    model=model.state_dict(),seed=seed,groups=groups,epochs=epochs),path)
    result=dict(checkpoint=str(path),train_groups=groups,train_cases=len(training),
                validation_cases=len(validation),runtime_seconds=round(time.time()-start,3),
                history=history)
    dest=Path(results);dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    return result

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--groups',type=int,default=600)
    ap.add_argument('--epochs',type=int,default=16)
    args=ap.parse_args()
    result=train(groups=args.groups,epochs=args.epochs)
    print(json.dumps({k:v for k,v in result.items() if k!='history'},indent=2))
