"""CPU fine-tuning on synthetic near-misses, without modifying v2 checkpoint.

Counterfactual and near-miss pairs use ground truth ONLY for the training loss.
Validation seeds are disjoint; checkpoint selection is not based on held-out eval.
"""
import argparse, json, random, time
from pathlib import Path
import torch
import torch.nn.functional as F
from twm_v2.model import loss_components
from twm_v2.data import paired_worlds, sample_example
from twm_v2.novel import novel_world
from twm_v2.stress import near_miss_pair
from twm.oracle import step as oracle_step
from twm.schema import World
from .model import restore_v2, TWM_JEPA_V22
from twm_v2.train import load as load_v2


def train(steps=280,seed=64002,base='checkpoints/twm_v2.pt',
          save='checkpoints/twm_v22.pt',lr=0.0009,log_every=50,ablate_calibration=False):
    torch.manual_seed(seed)
    torch.set_num_threads(min(2,torch.get_num_threads()))
    rng=random.Random(seed)
    model=load_v2(base) if ablate_calibration else restore_v2(base)
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                lr=lr,weight_decay=1e-5)
    history=[];t0=time.time()
    for i in range(1,steps+1):
        model.train()
        choice=rng.random()
        if choice<.65:
            k=rng.choice((1,2,3,4,6,8))
            d=rng.randint(4,50)
            pos,neg,action,tp,tn=near_miss_pair(rng,k,d)
        elif choice<.85:
            pos,neg,action,tp,tn=paired_worlds(rng,rng.choice(['train','new']))
        else:
            pos,action=novel_world(rng,k=rng.choice([0,1,3,4]),distractors=rng.randint(4,20),valid=True)
            # Same entities, action and facts; no applicable rule in the other world.
            neg=World(dict(pos.entities),frozenset(pos.facts),{})
            tp,pok=oracle_step(pos,action);tn,nok=oracle_step(neg,action)
            assert pok and not nok
        p=model(pos,action,tp);n=model(neg,action,tn)
        pl,pc=loss_components(p,pos,tp,True,matcher_weight=.60,jepa_weight=.04)
        nl,nc=loss_components(n,neg,tn,False,matcher_weight=.60,jepa_weight=.04)
        gap=p['validity']-n['validity']
        loss=.5*(pl+nl)+.40*F.softplus(2.0-gap)
        optimizer.zero_grad(set_to_none=True)
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        optimizer.step();model.update_ema()
        history.append({'step':i,'loss':float(loss.detach()),'gap':float(gap.detach()),
                        'family':'near_miss' if choice<.65 else 'rule_switch' if choice<.85 else 'no_rule'})
        if i==1 or i%log_every==0 or i==steps:
            print(f'{i}/{steps}: loss={loss.item():.4f}, gap={gap.item():.3f}',flush=True)
    dest=Path(save);dest.parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(model=model.state_dict(),dim=model.online.embed.names.bytes.embedding_dim,
                    layers=1,steps=steps,seed=seed,version=('twm_v2_relational' if ablate_calibration else 'twm_v22_calibrated')),dest)
    log=dest.with_suffix('.history.json')
    log.write_text(json.dumps({'steps':steps,'seed':seed,'lr':lr,'ablate_calibration':ablate_calibration,'seconds':round(time.time()-t0,2),
                               'history':history},ensure_ascii=False,indent=2),encoding='utf8')
    return model,history


def load(path='checkpoints/twm_v22.pt',device='cpu'):
    payload=torch.load(path,map_location=device,weights_only=True)
    assert payload['version']=='twm_v22_calibrated'
    model=TWM_JEPA_V22(dim=payload['dim'],layers=payload['layers']).to(device)
    model.load_state_dict(payload['model']);model.eval()
    return model


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--steps',type=int,default=280)
    ap.add_argument('--seed',type=int,default=64002)
    ap.add_argument('--lr',type=float,default=.0009)
    ap.add_argument('--base',default='checkpoints/twm_v2.pt')
    ap.add_argument('--save',default='checkpoints/twm_v22.pt')
    ap.add_argument('--log-every',type=int,default=50)
    ap.add_argument('--ablate-calibration',action='store_true',help='Train unchanged v2 network with identical hard-negative examples')
    a=ap.parse_args();train(**vars(a))
if __name__=='__main__':main()
