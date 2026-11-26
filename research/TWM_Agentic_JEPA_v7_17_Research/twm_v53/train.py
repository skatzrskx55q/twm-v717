"""Train/evaluate v5.3; the symbolic teacher is imported ONLY here (not in inference)."""
import argparse
import json
import random
from pathlib import Path
import torch
from .model import AddressSelector
from .inference import encode_query, collate, predict, rollout
from twm_v52.training_data import example, external_next, key_door_case
from dataclasses import replace
from twm.schema import World, bind_pattern
from twm.schema import Atom
from .stress import unseen_grammar, assess


def make_batch(seeds, *, forced=None, domain='generic', device='cpu'):
    pairs = [example(s, domain=domain, force_fire=(forced[i] if forced else None))
             for i, s in enumerate(seeds)]
    queries = [encode_query(w, a) for w, a in pairs]
    inputs = collate(queries, device=device)
    targets = torch.zeros_like(inputs[3], dtype=torch.long)
    for i, (q, (w, a)) in enumerate(zip(queries, pairs)):
        expected = external_next(w, a)
        for j, atom in enumerate(q.atoms):
            if atom not in w.facts and atom in expected.facts:
                targets[i, j] = 1
            elif atom in w.facts and atom not in expected.facts:
                targets[i, j] = 2
    return inputs, targets


def mixed_batch(seeds, *, family, forced, device='cpu'):
    if family == 'keys':
        pairs = [example(s, domain='keys', force_fire=forced[i]) for i,s in enumerate(seeds)]
    elif family == 'stress3':
        pairs = [unseen_grammar(s, max_arity=3, variable_count=3, force=forced[i])
                 for i,s in enumerate(seeds)]
    elif family == 'stress4':
        pairs = [unseen_grammar(s, max_arity=4, variable_count=4, force=forced[i])
                 for i,s in enumerate(seeds)]
    else:
        pairs = [example(s, force_fire=forced[i]) for i,s in enumerate(seeds)]
    queries = [encode_query(w, a) for w,a in pairs]
    inputs = collate(queries, device=device)
    targets = torch.zeros_like(inputs[3], dtype=torch.long)
    for i, (q, (w,a)) in enumerate(zip(queries,pairs)):
        expected = external_next(w,a)
        for j, atom in enumerate(q.atoms):
            if atom not in w.facts and atom in expected.facts:
                targets[i,j] = 1
            elif atom in w.facts and atom not in expected.facts:
                targets[i,j] = 2
    return inputs, targets


def train_mixed(model, *, steps=360, batch_size=24, lr=.002,
                seed=53, positive_weight=12.):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    trace = []
    family_counter = {x:0 for x in ('generic','keys','stress3','stress4')}
    for step in range(steps):
        r = rng.random()
        family = 'generic' if r < .4 else 'keys' if r < .65 else 'stress3' if r < .82 else 'stress4'
        family_counter[family] += 1
        # No huge padding from a four-argument world in a batch of small worlds.
        n = min(batch_size, 6) if family == 'stress4' else batch_size
        seeds = [rng.randrange(0, 1_000_000) for _ in range(n)]
        forced = [rng.random() < .55 for _ in seeds]
        data, labels = mixed_batch(seeds, family=family, forced=forced)
        model.train()
        loss = model.loss(*data, labels, positive_weight=positive_weight)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 50 == 0 or step == steps - 1:
            trace.append([step, round(loss.item(), 5), family])
    return trace, family_counter

def train(model, steps=350, batch_size=24, lr=.002, seed=53, positive_weight=12.):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    trace = []
    for step in range(steps):
        seeds = [rng.randrange(0, 1_000_000) for _ in range(batch_size)]
        forced = [rng.random() < .55 for _ in seeds]
        data, labels = make_batch(seeds, forced=forced)
        model.train()
        loss = model.loss(*data, labels, positive_weight=positive_weight)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 50 == 0 or step == steps - 1:
            trace.append([step, round(loss.item(), 5)])
    return trace


@torch.no_grad()
def evaluate(model, start_seed=1_000_000, count=200, domain='generic', rename=False, n_extra=3):
    exact = changes = changes_exact = noop = noop_exact = 0
    true_positive = false_positive = false_negative = 0
    universe_sizes = []
    for i in range(count):
        w, action = example(start_seed + i, domain=domain, rename=rename, n_extra=n_extra)
        expected = external_next(w, action)
        guess, log = predict(model, w, action)
        universe_sizes.append(log['candidates_examined'])
        exact += int(guess.facts == expected.facts)
        true_edits = w.facts ^ expected.facts
        pred_edits = w.facts ^ guess.facts
        true_positive += len(true_edits & pred_edits)
        false_positive += len(pred_edits - true_edits)
        false_negative += len(true_edits - pred_edits)
        if expected.facts != w.facts:
            changes += 1
            changes_exact += int(guess.facts == expected.facts)
        else:
            noop += 1
            noop_exact += int(guess.facts == expected.facts)
    prec = true_positive / max(1, true_positive + false_positive)
    recall = true_positive / max(1, true_positive + false_negative)
    return {'exact': exact, 'total': count, 'exact_rate': round(exact/count, 4),
            'changes_exact': f'{changes_exact}/{changes}',
            'noop_exact': f'{noop_exact}/{noop}', 'edit_tp': true_positive,
            'edit_fp': false_positive, 'edit_fn': false_negative,
            'edit_precision': round(prec, 4), 'edit_recall': round(recall, 4),
            'candidate_min': min(universe_sizes), 'candidate_max': max(universe_sizes),
            'candidate_avg': round(sum(universe_sizes)/len(universe_sizes), 2)}


@torch.no_grad()
def key_door_probe(model):
    w, action = key_door_case(fits=True, holds=True, near=True)
    expected = external_next(w, action)
    pred, log = predict(model, w, action)
    w_bad, a_bad = key_door_case(fits=False, holds=True, near=True)
    bad_expected = external_next(w_bad, a_bad)
    bad_pred, bad_log = predict(model, w_bad, a_bad)
    return {'success_exact': pred.facts == expected.facts,
            'failure_exact': bad_pred.facts == bad_expected.facts,
            'north_open': Atom('locked', ('north_door',)) not in pred.facts,
            'west_preserved': Atom('locked', ('west_door',)) in pred.facts,
            'universe': log['candidates_examined'],
            'bad_universe': bad_log['candidates_examined']}


@torch.no_grad()
def law_counterfactuals(model, count=100, seed=5_000_000):
    attempts = compared = both_exact = original_exact = changed_exact = differ = 0
    while compared < count and attempts < count * 100:
        w, a = example(seed + attempts, force_fire=False)
        attempts += 1
        rule = w.rules[a.name]
        narrowed = tuple(c for c in rule.conditions if bind_pattern(c, rule, a) in w.facts)
        if len(narrowed) == len(rule.conditions):
            continue
        alt = World(w.entities, w.facts, {a.name: replace(rule, conditions=narrowed)})
        target1, target2 = external_next(w, a), external_next(alt, a)
        if target1.facts == target2.facts:
            continue
        guess1, _ = predict(model, w, a)
        guess2, _ = predict(model, alt, a)
        compared += 1
        a_ok, b_ok = guess1.facts == target1.facts, guess2.facts == target2.facts
        original_exact += int(a_ok)
        changed_exact += int(b_ok)
        both_exact += int(a_ok and b_ok)
        differ += int(guess1.facts != guess2.facts)
    if compared != count:
        raise RuntimeError('Not enough discriminative counterfactual cases')
    return {'pairs':compared, 'both_exact':both_exact,
            'original_exact':original_exact, 'changed_exact':changed_exact,
            'different_predictions':differ}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=350)
    ap.add_argument('--curriculum', action='store_true')
    ap.add_argument('--batch', type=int, default=24)
    ap.add_argument('--seed', type=int, default=53)
    ap.add_argument('--positive-weight', type=float, default=12.)
    ap.add_argument('--output', default='results_v53/seed53.json')
    ap.add_argument('--checkpoint', default='checkpoints/v53_address_selector.pt')
    args = ap.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    model = AddressSelector()
    if args.curriculum:
        trace, family_counts = train_mixed(model, steps=args.steps, batch_size=args.batch,
                                          seed=args.seed, positive_weight=args.positive_weight)
    else:
        trace = train(model, steps=args.steps, batch_size=args.batch,
                      seed=args.seed, positive_weight=args.positive_weight)
        family_counts = {'generic':args.steps}
    result = {'version':'v5.3-research', 'seed': args.seed, 'steps':args.steps,
              'batch_size':args.batch, 'positive_weight':args.positive_weight,
              'curriculum':args.curriculum, 'families':family_counts,
              'loss':trace, 'generic':evaluate(model),
              'renamed':evaluate(model, start_seed=2_000_000, rename=True),
              'keys':evaluate(model, start_seed=3_000_000, domain='keys'),
              'counterfactual':law_counterfactuals(model),
              'key_door_probe':key_door_probe(model),
              'stress2':assess(model, max_arity=2, variable_count=3),
              'stress4':assess(model, max_arity=4, variable_count=4)}
    p = Path(args.output); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    ckpt = Path(args.checkpoint); ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'state_dict':model.state_dict(), 'config':{'dim':model.dim},
                'training':{'steps':args.steps,'seed':args.seed,'batch':args.batch,
                            'positive_weight':args.positive_weight, 'curriculum':args.curriculum}}, ckpt)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
