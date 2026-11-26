"""Offline CPU training of a multi-hop graph-neural pointer (v2.4)."""
import argparse,json,random,time
from pathlib import Path
import torch
from .data import multi_hop_episode
from .model import MultiHopTWM_V24,multi_hop_loss


def fit(steps=1200,seed=24011,hops=4,lr=.003,
        save='checkpoints/twm_v24_multihop.pt'):
    torch.manual_seed(seed);torch.set_num_threads(min(torch.get_num_threads(),2))
    rng=random.Random(seed)
    model=MultiHopTWM_V24(hops=hops,
           graph_checkpoint='checkpoints/twm_v23_graph_pointer.pt')
    model.graph.eval()
    opt=torch.optim.AdamW(list(model.aligner.parameters())+list(model.transfer_gate.parameters())+[model.mix],lr=lr)
    history=[];started=time.perf_counter()
    for k in range(1,steps+1):
        depth=rng.choices([1,2,3,4],[.23,.38,.28,.11])[0]
        example=multi_hop_episode(rng,'train',hops=depth,
                                 distractors=rng.randint(0,3),valid=True)
        model.train();loss=multi_hop_loss(model,example)
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(list(model.aligner.parameters())+list(model.transfer_gate.parameters()),1.)
        opt.step();history.append(float(loss.detach()))
        if k==1 or k%200==0 or k==steps:
            print(f'multihop {k}/{steps} loss={history[-1]:.4f} '
                  f'mean_50={sum(history[-50:])/len(history[-50:]):.4f}',flush=True)
    path=Path(save);path.parent.mkdir(parents=True,exist_ok=True)
    torch.save({'version':'TWM_v24_multihop','dim':48,'hops':hops,
                'seed':seed,'steps':steps,
                'aligner':model.aligner.state_dict(),
                'mix':model.mix.detach().clone(),
                'transfer_gate':model.transfer_gate.state_dict()},path)
    path.with_suffix('.history.json').write_text(json.dumps({
        'duration_s':round(time.perf_counter()-started,2),
        'seed':seed,'steps':steps,'hops':hops,
        'losses':history},ensure_ascii=False,indent=2),encoding='utf8')
    return model


def load(path='checkpoints/twm_v24_multihop.pt'):
    content=torch.load(path,map_location='cpu',weights_only=True)
    if content['version']!='TWM_v24_multihop':raise ValueError('wrong checkpoint')
    m=MultiHopTWM_V24(dim=content['dim'],hops=content['hops'],
                   graph_checkpoint='checkpoints/twm_v23_graph_pointer.pt')
    m.aligner.load_state_dict(content['aligner']);m.mix.data.copy_(content['mix']);m.transfer_gate.load_state_dict(content['transfer_gate'])
    m.eval();return m


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--steps',type=int,default=1200)
    p.add_argument('--seed',type=int,default=24011)
    p.add_argument('--hops',type=int,default=4)
    p.add_argument('--lr',type=float,default=.003)
    p.add_argument('--save',default='checkpoints/twm_v24_multihop.pt')
    z=p.parse_args();fit(**vars(z))
if __name__=='__main__':main()
