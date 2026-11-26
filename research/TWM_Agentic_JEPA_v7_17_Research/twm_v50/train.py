"""CPU supervised training with optional EMA JEPA auxiliary loss.

All labels are produced exclusively by data.oracle_next during TRAINING.
"""
import argparse
import json
import random
from pathlib import Path
import torch
from .model import UnifiedWorldModel
from .representation import encode_graphs
from .data import sample


def build_dataset(start, count, split='train', law='toggle'):
    return [sample(start + k, split=split, law=law) for k in range(count)]


@torch.no_grad()
def score(model, examples, threshold, edge_mode='normal', batch_size=64):
    model.eval()
    exact = total = pos_tp = pos_fp = pos_fn = 0
    for start in range(0, len(examples), batch_size):
        features, edges, before, target, mask = encode_graphs(examples[start:start+batch_size])
        if edge_mode == 'no_graph':
            edges.zero_()
        pred, _ = model.predict_bits(features, edges, mask, threshold=threshold)
        expected = target.int()
        ok = (pred.eq(expected) | ~mask).all(-1)
        exact += ok.sum().item()
        total += len(ok)
        flip_pred = pred.ne(before.int()) & mask
        flip_true = expected.ne(before.int()) & mask
        pos_tp += (flip_pred & flip_true).sum().item()
        pos_fp += (flip_pred & ~flip_true).sum().item()
        pos_fn += (~flip_pred & flip_true).sum().item()
    precision = pos_tp/max(1, pos_tp+pos_fp)
    recall = pos_tp/max(1, pos_tp+pos_fn)
    return {'exact': int(exact), 'worlds': int(total), 'exact_rate': exact/max(1,total),
            'flip_precision': round(precision, 4), 'flip_recall': round(recall,4),
            'flip_f1': round(2*precision*recall/max(1e-9,precision+recall),4)}


def fit(name, *, seed=13, epochs=3, train_count=4500, dim=48,
        graph_depth=4, jepa_weight=0.1, edges_off=False,
        out_dir='checkpoints', report_dir='results_v50'):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    data = build_dataset(11_000, train_count, 'train')
    val = build_dataset(75_000, 280, 'val')
    model = UnifiedWorldModel(dim=dim, graph_depth=graph_depth)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=1e-5)
    gen = random.Random(seed+110)
    batch_size = 48
    best = -1
    history = []
    for epoch in range(epochs):
        order = list(range(len(data)))
        gen.shuffle(order)
        total = loss_edit = loss_jepa = 0.
        for start in range(0, len(data), batch_size):
            picked = [data[i] for i in order[start:start+batch_size]]
            features, edges, before, after, mask = encode_graphs(picked)
            if edges_off:
                edges.zero_()
            opt.zero_grad(set_to_none=True)
            objective, losses = model.loss(features, edges, before, after, mask, jepa_weight)
            objective.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            model.update_ema()
            total += float(objective.detach())
            loss_edit += float(losses['edit'])
            loss_jepa += float(losses['jepa'])
        # Fix threshold on validation ONLY, not on test data.
        validations = {str(x): score(model, val, x, 'no_graph' if edges_off else 'normal')
                       for x in (.35, .45, .50, .55, .60, .65)}
        chosen = max(validations, key=lambda k: (validations[k]['exact'], validations[k]['flip_f1']))
        metric = validations[chosen]['exact']
        row = {'epoch':epoch+1, 'loss':round(total,3), 'edit':round(loss_edit,3),
               'jepa':round(loss_jepa,3), 'threshold':float(chosen),
               'validation':validations[chosen]}
        history.append(row)
        print(name, 'epoch', epoch+1, 'val_exact',f'{metric}/{len(val)}', 'thr',chosen,
              'flip_F1', validations[chosen]['flip_f1'], flush=True)
        if metric > best or (metric == best and validations[chosen]['flip_f1'] > best_f1):
            best = metric
            best_f1 = validations[chosen]['flip_f1']
            Path(out_dir).mkdir(exist_ok=True, parents=True)
            torch.save({'state_dict': model.state_dict(), 'config':{'dim':dim,'graph_depth':graph_depth},
                        'threshold':float(chosen), 'epoch':epoch+1,
                        'jepa_weight':jepa_weight, 'edges_off':edges_off, 'seed':seed},
                       Path(out_dir)/f'{name}.pt')
    summary = {'name':name, 'seed':seed,'epochs':epochs,'train_count':train_count,
               'validation_count':len(val),'validation_seed_start':75_000,
               'best_validation_exact':best, 'best_flip_f1':best_f1,
               'jepa_weight':jepa_weight,'edges_off':edges_off,'history':history}
    Path(report_dir).mkdir(exist_ok=True, parents=True)
    (Path(report_dir)/f'{name}_training.json').write_text(json.dumps(summary, indent=2))
    return summary


def load(path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    model = UnifiedWorldModel(**checkpoint['config'])
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    return model, checkpoint


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--train-count', type=int, default=4500)
    parser.add_argument('--model', default='jepa', choices=('jepa','no_jepa','no_graph'))
    args = parser.parse_args()
    fit(args.model, epochs=args.epochs, train_count=args.train_count,
        jepa_weight=0.15 if args.model!='no_jepa' else 0.,
        edges_off=(args.model == 'no_graph'))
