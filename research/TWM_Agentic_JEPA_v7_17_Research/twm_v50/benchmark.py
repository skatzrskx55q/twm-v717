"""Independent graph-size OOD evaluation, paired baselines, autonomous rollouts."""
import argparse
import json
from pathlib import Path
from .train import load, score, build_dataset
from .data import sample, oracle_next, make_graph
from .representation import encode_graphs


def baseline(g, mode):
    bits = list(g.bits)
    k, target = g.action
    if mode in ('local', 'overreach') and k in (1, 2):
        bits[target] ^= 1
    if mode == 'overreach' and k == 0:
        # A structural heuristic that detects two-edge graph reachability,
        # but ignores the latent gating facts of relays and controls.
        relays = {v for u, v, r in g.edges if r == 0 and u == target}
        lamps = {v for u, v, r in g.edges if r == 1 and u in relays}
        for lamp in lamps:
            bits[lamp] ^= 1
    return tuple(bits)


def baseline_scores(examples):
    results = {}
    for name in ('unchanged', 'local', 'overreach', 'informed_oracle_ceiling'):
        correct, flips_pred, flips_true, true_pos = 0, 0, 0, 0
        for g, target in examples:
            guess = oracle_next(g) if name == 'informed_oracle_ceiling' else baseline(g, name)
            correct += guess == target
            pred_flips = {i for i in range(len(g.bits)) if guess[i] != g.bits[i]}
            true_flips = {i for i in range(len(g.bits)) if target[i] != g.bits[i]}
            flips_pred += len(pred_flips)
            flips_true += len(true_flips)
            true_pos += len(pred_flips & true_flips)
        precision = true_pos/max(1,flips_pred)
        recall = true_pos/max(1,flips_true)
        results[name] = {'exact':correct,'worlds':len(examples),
                         'exact_rate':round(correct/len(examples),4),
                         'flip_f1':round(2*precision*recall/max(1e-9,precision+recall),4)}
    return results


def rollout_eval(model, *, threshold, seeds, horizon=5, split='test', law='toggle', edge_mode='normal'):
    """Each model step conditions on its OWN previously predicted bits, not oracle bits."""
    correct_full, correct_steps = 0, 0
    for seed in seeds:
        seq = sample(seed, split=split, law=law, rollout_steps=horizon)
        state = seq[0][0].bits
        all_correct = True
        for old, true_after in seq:
            predicted_input = old.new_bits(state)  # predicted autoregressive state
            feats, edges, _, _, mask = encode_graphs([(predicted_input, state)])
            if edge_mode == 'no_graph':
                edges.zero_()
            guessed, _ = model.predict_bits(feats, edges, mask, threshold=threshold)
            state = tuple(guessed[0, :len(old.types)].tolist())
            is_correct = state == true_after
            correct_steps += is_correct
            all_correct &= is_correct
        correct_full += all_correct
    return {'exact_rollouts':correct_full,'rollouts':len(seeds),
            'per_step_exact':correct_steps,'steps':horizon*len(seeds)}


def run(out='results_v50/independent_benchmark.json', *, test_count=250, horizon=5):
    import torch
    torch.set_num_threads(1)
    # No test seed or graph configuration is used during model selection.
    heldout = build_dataset(500_000, test_count, 'test')
    validation_style = build_dataset(600_000, test_count, 'val')
    unseen_law = build_dataset(700_000, test_count, 'test', law='set')
    results = {'config':{'test_seed_starts':[500000,600000,700000],
                         'test_world_count_per_condition':test_count,
                         'test_larger_graphs':True, 'unseen_law':'set_lamps_on_not_toggle',
                         'horizon':horizon}, 'methods':{}}
    results['methods']['baselines'] = baseline_scores(heldout)
    for name in ('jepa','no_jepa','no_graph'):
        model, checkpoint = load(f'checkpoints/{name}.pt')
        edges_mode = 'no_graph' if name=='no_graph' else 'normal'
        threshold = checkpoint['threshold']
        results['methods'][name] = {
            'threshold_val_only':threshold,'best_train_epoch':checkpoint['epoch'],
            'large_graph':score(model, heldout, threshold, edges_mode),
            'same_size_new_world':score(model, validation_style, threshold, edges_mode),
            'unseen_set_law':score(model, unseen_law, threshold, edges_mode),
            'rollout':rollout_eval(model, threshold=threshold,
                                   seeds=range(900_000,900_000+min(test_count,120)),horizon=horizon,
                                   edge_mode=edges_mode)}
    Path(out).parent.mkdir(exist_ok=True, parents=True)
    Path(out).write_text(json.dumps(results, indent=2,ensure_ascii=False))
    print(json.dumps(results, indent=2, ensure_ascii=False))
    return results

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--count', type=int, default=250)
    p.add_argument('--horizon', type=int, default=5)
    a = p.parse_args()
    run(test_count=a.count,horizon=a.horizon)
