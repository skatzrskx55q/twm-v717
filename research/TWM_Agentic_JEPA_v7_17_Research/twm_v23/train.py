"""Fast CPU training of demonstration-conditioned effect generation."""
import argparse,json,random,time
from pathlib import Path
import torch
from .data import episode
from .model import TWM_V23,supervised_loss


def fit(steps=500,seed=23012,dim=48,lr=.0025,
        valid_checkpoint='checkpoints/twm_v2_hardneg_only.pt',
        save='checkpoints/twm_v23_effect_decoder.pt',log_every=100):
    torch.manual_seed(seed);torch.set_num_threads(min(torch.get_num_threads(),2))
    rng=random.Random(seed);model=TWM_V23(dim,valid_checkpoint)
    optimizer=torch.optim.AdamW(model.effect_decoder.parameters(),lr=lr)
    hist=[];start=time.perf_counter()
    for i in range(1,steps+1):
        model.train()
        task=episode(rng,split='train',arity=rng.choice((2,3,4)),
                     noise_count=rng.choice((0,1,2,3,4)), valid=rng.random()<.7)
        loss,parts=supervised_loss(model,task)
        optimizer.zero_grad(set_to_none=True)
        loss.backward();torch.nn.utils.clip_grad_norm_(model.effect_decoder.parameters(),1)
        optimizer.step()
        hist.append({'step':i,'loss':float(loss.detach()),**parts})
        if i==1 or i%log_every==0 or i==steps:
            print(f'{i:4d}/{steps} train={float(loss.detach()):.4f}',flush=True)
    p=Path(save);p.parent.mkdir(parents=True,exist_ok=True)
    torch.save({'version':'TWM_v23_demo_pointer','dim':dim,'seed':seed,'steps':steps,
                'decoder':model.effect_decoder.state_dict(),
                'valid_checkpoint':'checkpoints/twm_v2_hardneg_only.pt'},p)
    (p.with_suffix('.history.json')).write_text(json.dumps({'seconds':round(time.perf_counter()-start,2),
                          'steps':steps,'seed':seed,'history':hist},indent=2),encoding='utf8')
    return model,hist


def load(path='checkpoints/twm_v23_effect_decoder.pt',
         valid_checkpoint='checkpoints/twm_v2_hardneg_only.pt'):
    checkpoint=torch.load(path,weights_only=True,map_location='cpu')
    assert checkpoint['version']=='TWM_v23_demo_pointer'
    model=TWM_V23(checkpoint['dim'],valid_checkpoint)
    model.effect_decoder.load_state_dict(checkpoint['decoder'])
    model.eval();return model


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--steps',type=int,default=500)
    p.add_argument('--seed',type=int,default=23012)
    p.add_argument('--dim',type=int,default=48)
    p.add_argument('--lr',type=float,default=.0025)
    p.add_argument('--valid-checkpoint',default='checkpoints/twm_v2_hardneg_only.pt')
    p.add_argument('--save',default='checkpoints/twm_v23_effect_decoder.pt')
    a=p.parse_args();fit(**vars(a))
if __name__=='__main__': main()
