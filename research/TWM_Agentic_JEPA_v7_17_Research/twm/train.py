"""Training. Oracle only imported in DATA / EVALUATION, never in the model."""
import argparse
import json
import random
from pathlib import Path
import numpy as np
import torch
from .data import sample_example
from .model import TWM_JEPA, objective


def fit(steps=600, dim=64, layers=2, lr=.0003, seed=42, save='checkpoints/twm_jepa.pt',
        log_every=50, device='auto'):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    rng = random.Random(seed)
    dev = torch.device('cuda' if device == 'auto' and torch.cuda.is_available() else
                       'cpu' if device == 'auto' else device)
    model = TWM_JEPA(dim=dim, layers=layers).to(dev)
    model.train()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=lr, weight_decay=0.0001)
    history = []
    for t in range(1, steps + 1):
        world, action, target, valid = sample_example(rng)
        pred = model(world, action, target)
        loss, parts = objective(pred, world, target, valid)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        model.update_ema()
        history.append(dict(step=t, total=float(loss.item()), **parts))
        if t == 1 or t % log_every == 0 or t == steps:
            print(f'[{t:>5}/{steps}] loss={loss.item():.4f} ' +
                  ' '.join(f'{k}={v:.3f}' for k, v in parts.items()), flush=True)
    path = Path(save)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'model': model.state_dict(), 'dim': dim, 'layers': layers,
                'steps': steps, 'seed': seed, 'version': 'twm_proto_v1'}, path)
    (path.parent / 'train_history.json').write_text(json.dumps(history, indent=2), encoding='utf-8')
    print('Saved', path, 'device', dev)
    return model, history


def load(path='checkpoints/twm_jepa.pt', device='cpu'):
    payload = torch.load(path, map_location=device, weights_only=True)
    model = TWM_JEPA(dim=payload['dim'], layers=payload['layers']).to(device)
    model.load_state_dict(payload['model'])
    model.eval()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=600)
    ap.add_argument('--dim', type=int, default=64)
    ap.add_argument('--layers', type=int, default=2)
    ap.add_argument('--lr', type=float, default=.0003)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--save', default='checkpoints/twm_jepa.pt')
    ap.add_argument('--log-every', type=int, default=50)
    ap.add_argument('--device', default='auto')
    args = ap.parse_args()
    fit(**vars(args))


if __name__ == '__main__':
    main()
