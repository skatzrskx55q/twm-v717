"""Fully supervised SET training. The reference is not imported by inference."""
import json,random,time,argparse
from pathlib import Path
import torch
from torch.nn import functional as F
from twm_v75.train import load as load_base
from .world import make_case,reference_joint,SCENARIOS
from .model import JointEffectsModel,PairwiseJointEffectsModel

def annotate(m,loc):
    labels=set(reference_joint(m))
    return torch.tensor([float(item in labels) for item in loc]),len(labels),sum(x in labels for x in loc)

def dataset(model,start,count,domain='train',scenarios=SCENARIOS,n=7,laws=4,heldout=False,amount_ood=False):
    data=[];info=dict(worlds=count,total_positive=0,retrieval_recall_numerator=0,
                       scenario_distribution={q:0 for q in scenarios},multi_edit=0)
    for k in range(count):
        scenario=scenarios[k%len(scenarios)]
        m=make_case(start+k,scenario,n=n,laws=laws,heldout=heldout,amount_ood=amount_ood,domain=domain)
        x,p,loc=model.features(m);y,npos,found=annotate(m,loc)
        info['total_positive']+=npos;info['retrieval_recall_numerator']+=found
        info['scenario_distribution'][scenario]+=1;info['multi_edit']+=int(npos>=2)
        data.append((x,p,y))
    return data,info

def save(model,seed,train_info,steps,out,base_path):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    ck=out/f'checkpoint_{seed}.pt'
    torch.save(dict(model=model.state_dict(),width=model.width,rounds=model.rounds,
                    seed=seed,steps=steps,base_checkpoint=base_path,base_frozen=True,architecture='pairwise' if isinstance(model,PairwiseJointEffectsModel) else 'plain'),ck)
    (out/f'train_{seed}.json').write_text(json.dumps(train_info,indent=2,ensure_ascii=False))
    return ck

def load(path):
    d=torch.load(path,map_location='cpu',weights_only=True)
    b=load_base(d['base_checkpoint'])
    model=(PairwiseJointEffectsModel if d.get('architecture')=='pairwise' else JointEffectsModel)(b,d['width'],d['rounds'])
    model.load_state_dict(d['model']);model.eval();return model

def train(seed=771,steps=1000,worlds=1200,lr=.0015,base_path='checkpoints_v75/checkpoint_751.pt',out='checkpoints_v77'):
    torch.set_num_threads(1);torch.manual_seed(seed);random.seed(seed)
    start=time.monotonic()
    model=JointEffectsModel(load_base(base_path))
    tr,train_dist=dataset(model,seed*100000,worlds,'training_v77_'+str(seed))
    va,val_dist=dataset(model,seed*100000+50000,240,'validation_v77_'+str(seed))
    rng=random.Random(seed*23);optim=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=lr,weight_decay=.0001)
    best=-1;weights=None;logs=[]
    for step in range(steps):
        model.train();optim.zero_grad()
        for _ in range(12):
            x,p,y=tr[rng.randrange(len(tr))]
            logits=model.logits(x,p)
            # Penalize false edits on unchanged worlds, plus nontrivial missed edits.
            loss=F.binary_cross_entropy_with_logits(logits,y,weight=1+2*y)
            (loss/12).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.0);optim.step()
        if step%100==0 or step==steps-1:
            model.eval();right=0;f1=0
            with torch.no_grad():
                for x,p,y in va:
                    pred=model.logits(x,p).sigmoid()>.5; truth=y>.5
                    right+=int(bool(torch.equal(pred,truth)))
            logs.append(dict(step=step,validation_set_exact=right,total=len(va)))
            if right>best:
                best=right;weights={k:v.detach().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(weights);model.eval()
    report=dict(seed=seed,steps=steps,worlds=worlds,seconds=round(time.monotonic()-start,2),
                train_distribution=train_dist,validation_distribution=val_dist,logs=logs,best_validation_set_exact=best)
    save(model,seed,report,steps,out,base_path)
    return model,report

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,default=771);ap.add_argument('--steps',type=int,default=1000);ap.add_argument('--worlds',type=int,default=1200);ap.add_argument('--out',default='checkpoints_v77');args=ap.parse_args()
    _,info=train(args.seed,args.steps,args.worlds,out=args.out);print(info['logs'][-1],info['seconds'])


def pair_labels(m,locations):
    """Training-only labels: directional opposition j -> i when j outranks i.

    A pair conflicts if both are individually applicable but their combined
    declared effects violate a resource bound or disagree on one exact fact.
    """
    from twm_v75.world import truth,numeric_legal,enumerate_bindings
    from twm_v76.world import single_cases
    from .world import delta
    cases=single_cases(m);possible=[]
    for j,k in locations:
        c=cases[j];u,v,w=list(enumerate_bindings(c))[k]
        possible.append((j,u,v,bool(truth(c.law.expr,c,u,v,w) and numeric_legal(c,u,v))))
    n=len(possible);t=torch.zeros((n,n))
    stocks=dict(zip(m.state.entities,m.state.stocks));caps=dict(zip(m.state.entities,m.state.capacities))
    for i,(j,u,v,yes) in enumerate(possible):
        for b,(jj,uu,vv,yy) in enumerate(possible):
            if i==b or not yes or not yy or m.proposals[jj].priority<=m.proposals[j].priority:continue
            li=cases[j].law;lb=cases[jj].law
            relational=(li.effect_predicate==lb.effect_predicate and u==uu and v==vv and li.relation_add!=lb.relation_add)
            combined=delta(li,u,v)
            for node,change in delta(lb,uu,vv).items():combined[node]=combined.get(node,0)+change
            numerical=any(not(0<=stocks[node]+dv<=caps[node]) for node,dv in combined.items())
            t[i,b]=float(relational or numerical)
    return t

def train_pairwise(seed=773,steps=1400,worlds=1600,lr=.0013,
        base_path='checkpoints_v75/checkpoint_751.pt',out='checkpoints_v77',
        scenarios=SCENARIOS):
    torch.set_num_threads(1);torch.manual_seed(seed);random.seed(seed)
    t0=time.monotonic();rng=random.Random(seed*23)
    model=PairwiseJointEffectsModel(load_base(base_path))
    data=[]
    distribution=dict(total_positive=0,retrieval_matched=0,directed_pair_conflicts=0)
    for k in range(worlds):
        scenario=scenarios[k%len(scenarios)]
        m=make_case(seed*100000+k,scenario,domain='pairtrain_'+str(seed))
        x,p,loc=model.features(m);y,np,found=annotate(m,loc)
        pl=pair_labels(m,loc)
        data.append((x,p,y,pl))
        distribution['total_positive']+=np;distribution['retrieval_matched']+=found
        distribution['directed_pair_conflicts']+=int(pl.sum())
    val=[]
    for k in range(240):
        m=make_case(seed*100000+50000+k,SCENARIOS[k%6],domain='pairvalidation_'+str(seed))
        x,p,loc=model.features(m);y,_,_=annotate(m,loc)
        val.append((x,p,y))
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=lr,weight_decay=.0001)
    logs=[];best=-1;weights=None
    for step in range(steps):
        model.train();optimizer.zero_grad()
        for _ in range(12):
            x,p,y,pl=data[rng.randrange(len(data))]
            logits,pair_logits=model.logits_and_pairs(x,p)
            loss=F.binary_cross_entropy_with_logits(logits,y,weight=1+2*y)
            mask=1-torch.eye(pl.shape[0]);weight=1+12*pl
            pair_loss=(F.binary_cross_entropy_with_logits(pair_logits,pl,reduction='none')*weight*mask).sum()/max(1,mask.sum())
            ((loss+.35*pair_loss)/12).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2);optimizer.step()
        if step%100==0 or step==steps-1:
            model.eval();exact=0
            with torch.no_grad():
                for x,p,y in val:
                    exact+=int(torch.equal(model.logits(x,p).sigmoid()>.5,y>.5))
            logs.append(dict(step=step,validation_exact=f'{exact}/{len(val)}'))
            if exact>best:
                best=exact;weights={k:v.detach().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(weights);model.eval()
    rep=dict(seed=seed,steps=steps,worlds=worlds,seconds=round(time.monotonic()-t0,2),
             train_distribution=distribution,training_scenarios=list(scenarios),logs=logs,best_validation_exact=best)
    save(model,seed,rep,steps,out,base_path)
    return model,rep
