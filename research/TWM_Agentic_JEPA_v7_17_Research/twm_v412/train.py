"""CPU training for a learned joint partial-evidence matching diagnostic.

Only synthetic training/evaluation code produces labeled samples.  The trained
network is a SECONDARY veto; joint posterior and probe policy are algorithmic.
"""
import argparse,json,random
from pathlib import Path
import torch
from torch.nn import functional as F
from .model import JointEvidenceNet,evidence_features,FEATURE_DIM

def make_batch(rng,size,noise_rates=(0,.03,.06,.10,.15)):
    xs=[];ys=[]
    for k in range(size):
        same=bool(k%2)
        profile=[rng.randrange(2) for _ in range(8)]
        other=profile[:] if same else [rng.randrange(2) for _ in range(8)]
        # Some hard negatives differ at just 1 or 2 contexts.
        if not same and rng.random()<.6:
            other=profile[:]
            for j in rng.sample(range(8),rng.choice((1,2,3))):other[j]^=1
        noise=rng.choice(noise_rates)
        a={};b={}
        for side,law,out in [('a',profile,a),('b',other,b)]:
            for j in rng.sample(range(8),rng.randrange(2,9)):
                out[j]=[int(law[j]^(rng.random()<noise))
                        for _ in range(rng.choice((1,1,1,2,3)))]
        xs.append(evidence_features(a,b));ys.append(float(same))
    return torch.stack(xs),torch.tensor(ys,dtype=torch.float32)

def train(seed=41202,steps=550,output='checkpoints/twm_v412_joint.pt'):
    torch.set_num_threads(1);torch.manual_seed(seed)
    rng=random.Random(seed);net=JointEvidenceNet();opt=torch.optim.AdamW(net.parameters(),lr=.0015)
    history=[]
    for step in range(steps):
        x,y=make_batch(rng,128)
        loss=F.binary_cross_entropy_with_logits(net(x),y)
        opt.zero_grad();loss.backward();opt.step()
        if (step+1)%110==0:
            vx,vy=make_batch(random.Random(seed+step+23000),1024)
            with torch.no_grad():acc=float(((net(vx).sigmoid()>.5)==(vy>.5)).float().mean())
            history.append({'step':step+1,'loss':round(float(loss),5),
                            'validation_accuracy':round(acc,5)})
    x,y=make_batch(random.Random(seed+991001),4000)
    with torch.no_grad():score=float(((net(x).sigmoid()>.5)==(y>.5)).float().mean())
    path=Path(output);path.parent.mkdir(exist_ok=True,parents=True)
    torch.save({'version':'v412','features':FEATURE_DIM,'hidden':net.hidden,'state_dict':net.state_dict()},path)
    report={'seed':seed,'steps':steps,'independent_heldout_pair_accuracy':round(score,5),
        'history':history,'note':'neural SECONDARY pair matching/veto only; Bayesian posterior and planner are symbolic'}
    path.with_suffix('.pt.train.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=41202)
    p.add_argument('--steps',type=int,default=550)
    p.add_argument('--out',default='checkpoints/twm_v412_joint.pt')
    v=p.parse_args();print(json.dumps(train(v.seed,v.steps,v.out),indent=2))
