"""Train anytime cross-graph neural alignment on short synthetic routes.

Labels (the true alignment, causal deltas and route depths) exist ONLY in this
training module, and are never imported by inference-only twm_v25.model.
"""
import argparse,json,random,time
from pathlib import Path
import torch
from .model import AdaptiveTWMV25,adaptive_loss
from .data import multi_hop_episode


def load(path='checkpoints/twm_v25_anytime.pt',early_stop=True):
    state=torch.load(path,map_location='cpu',weights_only=True)
    if state.get('version')!='twm_v25_anytime':raise ValueError('Not a v2.5 checkpoint')
    model=AdaptiveTWMV25(max_steps=state['max_steps'],early_stop=early_stop,
                        graph_checkpoint='checkpoints/twm_v23_graph_pointer.pt')
    model.aligner.load_state_dict(state['aligner'])
    model.transfer_gate.load_state_dict(state['transfer_gate'])
    model.mix.data.copy_(state['mix'])
    model.eval()
    return model


def fit(steps=800,seed=25011,lr=.003,max_train_hops=4,max_steps=10,
        save='checkpoints/twm_v25_anytime.pt',resume_v24=True):
    torch.manual_seed(seed);torch.set_num_threads(min(torch.get_num_threads(),2))
    rng=random.Random(seed)
    model=AdaptiveTWMV25(max_steps=max_steps,early_stop=True,
                         graph_checkpoint='checkpoints/twm_v23_graph_pointer.pt')
    if resume_v24:
        pretrained=torch.load('checkpoints/twm_v24_multihop.pt',weights_only=True,map_location='cpu')
        model.transfer_gate.load_state_dict(pretrained['transfer_gate'])
        model.mix.data.copy_(pretrained['mix'])
    params=list(model.aligner.parameters())+list(model.transfer_gate.parameters())+[model.mix]
    opt=torch.optim.AdamW(params,lr=lr)
    history=[];started=time.perf_counter()
    for k in range(1,steps+1):
        depth=rng.randint(1,max_train_hops)
        task=multi_hop_episode(rng,split='train',hops=depth,
                        distractors=rng.randint(0,4),valid=True)
        model.train();opt.zero_grad(set_to_none=True)
        loss=adaptive_loss(model,task,depth=depth,halt_weight=.08)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.)
        opt.step();history.append(float(loss.detach()))
        if k==1 or k%100==0 or k==steps:
            print(f'v25 step {k}/{steps}: loss={history[-1]:.4f} mean50={sum(history[-50:])/len(history[-50:]):.4f}',flush=True)
    save=Path(save);save.parent.mkdir(parents=True,exist_ok=True)
    torch.save({'version':'twm_v25_anytime','max_steps':max_steps,'max_train_hops':max_train_hops,
             'seed':seed,'steps':steps,'aligner':model.aligner.state_dict(),
             'transfer_gate':model.transfer_gate.state_dict(),
             'mix':model.mix.detach().clone()},save)
    save.with_suffix('.history.json').write_text(json.dumps({
             'version':'twm_v25_anytime','seed':seed,'steps':steps,
             'max_train_hops':max_train_hops,'max_steps':max_steps,
             'duration_s':round(time.perf_counter()-started,2),'losses':history},indent=2))
    model.eval();return model


def main():
    p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=800)
    p.add_argument('--seed',type=int,default=25011)
    p.add_argument('--lr',type=float,default=.003)
    p.add_argument('--max-train-hops',type=int,default=4)
    p.add_argument('--max-steps',type=int,default=10)
    p.add_argument('--save',default='checkpoints/twm_v25_anytime.pt')
    a=p.parse_args();fit(**vars(a))
if __name__=='__main__':main()
