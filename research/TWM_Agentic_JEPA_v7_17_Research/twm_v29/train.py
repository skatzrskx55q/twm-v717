"""Train v2.9 neural alignment support head: ground truth used ONLY here.

Binary labels: graph structure preserved vs deliberately invalidated. A label
is not derived from predicted target edits. Only saved neural aligner features
are supplied to the head. This is discriminative uncertainty calibration,
not learning arbitrary new world rules.
"""
from __future__ import annotations
import argparse,json,random
from pathlib import Path
import torch
from torch.nn import functional as F
from twm_v23.types import Demonstration
from twm_v28.model import load as load_v28
from .ood_data import make_structural_trial
from .predictor import GroundingConfidence,feature_rows


def sample_features(seed=29101,per_family=60,hops=(2,4,7)):
    torch.set_num_threads(1)
    predictor=load_v28(selector_variant='v28')
    aligner=predictor.binder.aligner.eval()
    rng=random.Random(seed)
    # Reserve *entire graph grammars* for final OOD: 4-ary, fork and
    # argument-role corruption are NOT in the grounding-head training set.
    positive=('binary','ternary')
    negative=('bridge_broken','predicate_swap')
    samples=[];labels=[];families={}
    for family in positive+negative:
        n=0
        for j in range(per_family):
            trial=make_structural_trial(rng,grammar=family,hops=hops[j%len(hops)],
                           difficulty='paired',seed_label=f'cal{seed}_{j}_{family}')
            o=next(x for x in trial.observations if x.performed)
            with torch.no_grad():
                cache=aligner(Demonstration(o.before,o.action,o.after),
                              trial.target,trial.target_action,force_full=True)
            remote_edits=trial.causal
            # Source facts are from the first ACTED source, exactly matching
            # raw.causal from the generator. At training it is permitted to use.
            for op,atom in remote_edits:
                rows=feature_rows(cache,atom.args,set(o.action.args),o.before,trial.target)
                for row in rows:
                    samples.append(row);labels.append(float(family in positive));n+=1
        families[family]=n
    return torch.tensor(samples),torch.tensor(labels),families


def train(seed=29101,per_family=75,epochs=140,out='checkpoints/twm_v29_grounding.pt'):
    torch.manual_seed(seed)
    x,y,fam=sample_features(seed,per_family)
    vx,vy,_=sample_features(seed+59319,max(12,per_family//4))
    mean=x.mean(0);std=x.std(0).clamp(min=.05)
    model_norm_note=True
    # Train normalized features without changing the underlying pretrained
    # graph aligner or causal effect selector.
    model=GroundingConfidence()
    model.mean.copy_(mean);model.std.copy_(std)
    optim=torch.optim.AdamW(model.parameters(),lr=.008,weight_decay=.001)
    best=None;best_acc=-1;best_loss=999
    for epoch in range(epochs):
        model.train();optim.zero_grad()
        logits=model(x)
        loss=F.binary_cross_entropy_with_logits(logits,y)
        loss.backward();optim.step()
        model.eval()
        with torch.no_grad():
            val_logits=model(vx)
            vl=float(F.binary_cross_entropy_with_logits(val_logits,vy))
            acc=float(((val_logits.sigmoid()>=.5)==vy.bool()).float().mean())
            if acc>best_acc or (acc==best_acc and vl<best_loss):
                best_acc,best_loss=acc,vl
                best={k:v.detach().clone() for k,v in model.state_dict().items()}
    # The checkpoint's normalization is loaded into the inference head as an
    # explicit wrapper so features cannot drift across CLI/test invocations.
    model.load_state_dict(best)
    path=Path(out);path.parent.mkdir(parents=True,exist_ok=True)
    torch.save({'version':'twm_v29_grounding_v1','state_dict':model.state_dict(),
                'mean':mean,'std':std,'seed':seed,'families':fam},path)
    return {'n_train':len(y),'n_val':len(vy),'val_accuracy':best_acc,
            'val_bce':best_loss,'families':fam,'seed':seed,'per_family':per_family,
            'epochs':epochs}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=29101)
    p.add_argument('--per-family',type=int,default=75);p.add_argument('--epochs',type=int,default=140)
    p.add_argument('--out',default='checkpoints/twm_v29_grounding.pt')
    a=p.parse_args();print(json.dumps(train(a.seed,a.per_family,a.epochs,a.out),indent=2))
