"""Train the one-hop graph-aware entity pointer on a mixture of direct and indirect examples."""
import argparse,json,random,time
from pathlib import Path
import torch
from .data import episode, indirect_episode
from .graph import GraphTWM_V23,graph_loss


def fit(steps=1800,seed=23033,save='checkpoints/twm_v23_graph_pointer.pt',lr=.002):
    torch.manual_seed(seed);torch.set_num_threads(min(2,torch.get_num_threads()))
    rng=random.Random(seed);model=GraphTWM_V23()
    opt=torch.optim.AdamW(model.graph.parameters(),lr=lr)
    hist=[];start=time.perf_counter()
    for step in range(1,steps+1):
        task=(indirect_episode(rng,'train') if rng.random()<.38 else
              episode(rng,split='train',noise_count=rng.randint(0,5),valid=True))
        model.train();loss=graph_loss(model,task)
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.graph.parameters(),1.0)
        opt.step();hist.append(float(loss.detach()))
        if step==1 or step%300==0 or step==steps:
            print(f'graph {step}/{steps} loss={hist[-1]:.4f}',flush=True)
    p=Path(save);p.parent.mkdir(exist_ok=True,parents=True)
    torch.save({'version':'TWM_v23_graph','dim':48,'steps':steps,'seed':seed,
                'decoder':model.graph.state_dict()},p)
    p.with_suffix('.history.json').write_text(json.dumps({'seconds':round(time.perf_counter()-start,2),
                   'steps':steps,'seed':seed,'losses':hist},indent=2),encoding='utf8')
    return model


def load(path='checkpoints/twm_v23_graph_pointer.pt'):
    payload=torch.load(path,map_location='cpu',weights_only=True)
    assert payload['version']=='TWM_v23_graph'
    model=GraphTWM_V23(payload['dim']);model.graph.load_state_dict(payload['decoder'])
    model.eval();return model


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--steps',type=int,default=1800)
    p.add_argument('--seed',type=int,default=23033)
    p.add_argument('--save',default='checkpoints/twm_v23_graph_pointer.pt')
    p.add_argument('--lr',type=float,default=.002)
    a=p.parse_args();fit(**vars(a))
if __name__=='__main__':main()
