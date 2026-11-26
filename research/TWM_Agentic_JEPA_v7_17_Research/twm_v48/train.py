"""CPU fine-tuning on graph-shift worlds. This module is training ONLY.

Labels contain the hidden synthetic source/target mapping and causal edit
selection. Labels are NEVER supplied to twm_v48.model at inference time.
"""
import argparse,json,random,time
from pathlib import Path
import torch
from twm_v46.train import loss_on_task
from .data import graph_shift_task
from .model import load

TRAIN_MODES=('cycle','diamond','shortcuts','target_clutter','hybrid',
             'homogeneous','homogeneous_cycle','homogeneous_diamond',
             'broken_cycle','ambiguous_cycle')


def train(steps=240,seed=48011,source='checkpoints/twm_v46_graph.pt',
          destination='checkpoints/twm_v48_graph.pt',verbose=True):
    torch.set_num_threads(1)
    torch.manual_seed(seed);rng=random.Random(seed)
    net=load(source,hops=18)
    net.train()
    optim=torch.optim.AdamW(net.parameters(),lr=.00055,weight_decay=.0001)
    trace=[];start=time.time()
    for it in range(steps):
        mode=rng.choice(TRAIN_MODES)
        depth=rng.choice((2,3,4,5,6,8,10,12))
        # Train on relation arity 2/3; arity 4 and deeper 13..16 OOD.
        task=graph_shift_task(rng,mode,depth=depth,arity=rng.choice((2,3)),
                              distractors=rng.choice((3,4,5)),noise_edits=True,
                              effects=rng.choice((1,2)))
        optim.zero_grad(set_to_none=True)
        loss=loss_on_task(net,task)
        if not torch.isfinite(loss):raise RuntimeError('non-finite loss')
        loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5.)
        optim.step()
        if (it+1)%40==0:
            trace.append({'step':it+1,'loss':round(loss.item(),5)})
            if verbose:print(trace[-1],flush=True)
    path=Path(destination);path.parent.mkdir(exist_ok=True,parents=True)
    torch.save({'version':'twm_v48','hidden':40,'hops':18,'state_dict':net.state_dict(),
                'seed':seed,'steps':steps},path)
    summary={'seed':seed,'steps':steps,'seconds':round(time.time()-start,2),
             'train_modes':TRAIN_MODES,'train_arities':[2,3],
             'train_depths':[2,3,4,5,6,8,10,12],
             'validation_arity':4,'validation_depths':[13,16],
             'training_only_hidden_labels':'entity correspondence and causal change masks',
             'trace':trace}
    path.with_suffix(path.suffix+'.train.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    net.eval();return net,summary

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=240)
    p.add_argument('--seed',type=int,default=48011)
    p.add_argument('--out',default='checkpoints/twm_v48_graph.pt')
    z=p.parse_args();train(z.steps,z.seed,destination=z.out)
