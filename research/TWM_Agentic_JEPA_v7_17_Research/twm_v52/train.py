"""Standalone reproducible CPU training + true held-out seed evaluation."""
import argparse
import json
import random
from pathlib import Path
import torch

from .inference import encode_query, collate, predict, rollout
from .model import RuleConditionedModel
from twm.schema import Atom
from .training_data import example, external_next, key_door_case
from .validation import law_counterfactuals


def batch(seeds, device='cpu', *, rename=False, domain='generic', forced=None):
    pairs = [example(seed, rename=rename, domain=domain,
                     force_fire=(forced[i] if forced is not None else None))
             for i, seed in enumerate(seeds)]
    queries = [encode_query(w, a) for w, a in pairs]
    inputs = collate(queries, device=device)
    outputs = [external_next(w, a) for w, a in pairs]
    edit = torch.zeros_like(inputs[2][..., 0])
    for i, (query, (w, _), after) in enumerate(zip(queries, pairs, outputs)):
        for j, atom in enumerate(query.atoms):
            edit[i, j] = float((atom in w.facts) != (atom in after.facts))
    return inputs, edit


def train(model, *, steps=600, batch_size=64, lr=.002, seed=52, device='cpu'):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    losses = []
    for step in range(steps):
        inputs, labels = batch([rng.randrange(0, 1_000_000) for _ in range(batch_size)], device,
                               forced=[rng.random() < .55 for _ in range(batch_size)])
        model.train()
        loss = model.loss(*inputs, labels)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 50 == 0 or step == steps - 1:
            losses.append((step, round(float(loss.detach()), 5)))
    return losses


@torch.no_grad()
def evaluate(model, *, count=200, start_seed=1_000_000, rename=False, domain='generic'):
    correct, total_atoms, correct_atoms, no_change, no_change_correct = 0, 0, 0, 0, 0
    changes, changes_correct = 0, 0
    for s in range(start_seed, start_seed + count):
        w, a = example(s, rename=rename, domain=domain)
        expected = external_next(w, a)
        predicted, _ = predict(model, w, a)
        correct += int(predicted.facts == expected.facts)
        atoms = set(w.facts) | set(expected.facts) | set(predicted.facts)
        total_atoms += len(atoms)
        correct_atoms += sum((fact in expected.facts) == (fact in predicted.facts) for fact in atoms)
        if w.facts == expected.facts:
            no_change += 1
            no_change_correct += int(predicted.facts == expected.facts)
        else:
            changes += 1
            changes_correct += int(predicted.facts == expected.facts)
    return dict(exact=correct, total=count, exact_rate=round(correct / count, 4),
                fact_accuracy=round(correct_atoms / max(total_atoms, 1), 4),
                noop_exact=f'{no_change_correct}/{no_change}',
                changes_exact=f'{changes_correct}/{changes}')


@torch.no_grad()
def counterfactual_probe(model):
    w, a = key_door_case(fits=False, holds=True, near=True, require_fit=True)
    w2, _ = key_door_case(fits=False, holds=True, near=True, require_fit=False)
    before_locked = Atom('locked', ('north_door',)) in w.facts
    assert before_locked and w.facts == w2.facts and a.args == ('Anna', 'red_key', 'north_door')
    pred1, _ = predict(model, w, a)
    pred2, _ = predict(model, w2, a)
    expected1, expected2 = external_next(w, a), external_next(w2, a)
    return dict(rule_requires_fit={'correct': pred1.facts == expected1.facts,
                                   'locked': Atom('locked', ('north_door',)) in pred1.facts},
                rule_without_fit={'correct': pred2.facts == expected2.facts,
                                  'locked': Atom('locked', ('north_door',)) in pred2.facts},
                predictions_differ=pred1.facts != pred2.facts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps', type=int, default=600)
    parser.add_argument('--batch', type=int, default=64)
    parser.add_argument('--seed', type=int, default=52)
    parser.add_argument('--output', default='results_v52/first_run.json')
    parser.add_argument('--checkpoint', default='checkpoints/v52_rule_conditioned.pt')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    model = RuleConditionedModel()
    losses = train(model, steps=args.steps, batch_size=args.batch, seed=args.seed)
    results = {'version': 'v5.2-experiment', 'train_steps': args.steps,
               'batch_size': args.batch, 'seed': args.seed, 'loss_trace': losses,
               'heldout_generic': evaluate(model),
               'heldout_renamed': evaluate(model, start_seed=2_000_000, rename=True),
               'heldout_keys': evaluate(model, start_seed=3_000_000, domain='keys'),
               'counterfactual': counterfactual_probe(model),
               'counterfactual_100_pairs': law_counterfactuals(model)}
    output = Path(args.output); output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding='utf-8')
    checkpoint = Path(args.checkpoint); checkpoint.parent.mkdir(exist_ok=True, parents=True)
    torch.save({'state_dict': model.state_dict(), 'config': {'dim': model.dim},
                'training': {'steps': args.steps, 'seed': args.seed, 'batch': args.batch}}, checkpoint)
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
