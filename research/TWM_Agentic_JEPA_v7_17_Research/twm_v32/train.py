"""Reproducible CPU-only supervised training; targets exist ONLY in data.py.

Learned policy is about reliability of SOURCE OBSERVATIONS under a synthetic
regime-marker assumption; NEVER interpret as hidden law completeness discovery.
"""
from __future__ import annotations
import argparse,json,time,random
from pathlib import Path
import torch
from torch.nn import functional as F
from twm_v32.data import make_cases
from twm_v32.gate import EvidenceGate,evidence_features,MERGE,RULE_ONLY,ABSTAIN

KINDS=('matched','stable','foreign','without_tag','mixed_sources','no_control')

def tensors(cases):
    return torch.stack([evidence_features(c.world,c.action,c.observations) for c in cases]),torch.tensor([c.label for c in cases],dtype=torch.long)

def evaluate(model,cases,threshold=.75):
    x,y=tensors(cases)
    with torch.no_grad():
        p=model(x).softmax(-1)
        pred=p.argmax(-1)
        pred=torch.where(p.max(-1).values>=threshold,pred,torch.tensor(ABSTAIN))
    rows={}
    for kind in KINDS:
        ix=torch.tensor([i for i,t in enumerate(cases) if t.source_kind==kind])
        rows[kind]={'n':len(ix),'correct':int((pred[ix]==y[ix]).sum()),
                    'abstained':int((pred[ix]==ABSTAIN).sum()),
                    'merged':int((pred[ix]==MERGE).sum()),
                    'rule_only':int((pred[ix]==RULE_ONLY).sum())}
    return {'n':len(cases),'accuracy':float((pred==y).float().mean()),'by_kind':rows,
            'false_merge_when_abstain_required':int(((y==ABSTAIN)&(pred==MERGE)).sum())}

def train(seed=32001,n_each=230,epochs=140,save='checkpoints/twm_v32_gate.pt',
          metrics='results_v32/train.json'):
    t0=time.perf_counter();random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(1)
    training=make_cases(seed,n_each,depths=(2,4,7),difficulty='paired')
    validation=make_cases(seed+81001,max(30,n_each//4),depths=(3,5,9),difficulty='paired')
    x,y=tensors(training);xv,yv=tensors(validation)
    model=EvidenceGate(dim=48)
    optim=torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=0.0001)
    best_loss=float('inf');best=None;wait=0
    for epoch in range(epochs):
        model.train();order=torch.randperm(len(x))
        for ii in order.split(128):
            z=model(x[ii]);loss=F.cross_entropy(z,y[ii])
            optim.zero_grad();loss.backward();optim.step()
        model.eval()
        with torch.no_grad():
            val=float(F.cross_entropy(model(xv),yv))
        if val<best_loss-0.00001:
            best_loss=val;best={k:t.clone() for k,t in model.state_dict().items()};wait=0
        else:
            wait+=1
        if wait>=30:break
    model.load_state_dict(best);model.eval()
    train_stats=evaluate(model,training);val_stats=evaluate(model,validation)
    checkpoint=Path(save);checkpoint.parent.mkdir(exist_ok=True,parents=True)
    torch.save({'version':'v32_evidence_gate_1','dim':48,'state_dict':best,
                'training_seed':seed,'n_train':len(training),
                'val_loss':best_loss},checkpoint)
    out={'seed':seed,'epochs_completed':epoch+1,'train':train_stats,
         'heldout_validation':val_stats,'val_seed':seed+81001,
         'seconds':round(time.perf_counter()-t0,2),
         'method':'Supervised selection of source-evidence routing; NO joint retraining of other modules; synthetic regime markers; no completeness inference.'}
    Path(metrics).parent.mkdir(exist_ok=True,parents=True)
    Path(metrics).write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(out,ensure_ascii=False,indent=2))
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=32001)
    p.add_argument('--each',type=int,default=230);p.add_argument('--epochs',type=int,default=140)
    a=p.parse_args();train(seed=a.seed,n_each=a.each,epochs=a.epochs)
