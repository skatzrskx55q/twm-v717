"""Held-out tests, genuine autonomous rollout. Oracle never passed to model."""
import argparse
import json
import random
from .data import sample_example, episode, canonical_demo, rules_for
from .oracle import step as oracle_step
from .train import load
from .schema import World, Atom, Action


def one_step(model, split, n=100, seed=192):
    rng = random.Random(seed)
    scores = {'valid_correct': 0, 'exact_next_state': 0, 'noop_exact': 0, 'all_reject_valid_correct': 0, 'frame_errors': 0,
              'changed_true_positive': 0, 'changed_predicted': 0, 'changed_expected': 0}
    for _ in range(n):
        world, action, target, ok = sample_example(rng, split)
        pred, valid, _ = model.predict(world, action)
        scores['valid_correct'] += int(valid == ok)
        scores['exact_next_state'] += int(pred.facts == target.facts)
        scores['noop_exact'] += int(world.facts == target.facts)
        scores['all_reject_valid_correct'] += int(not ok)
        changed_true = world.facts.symmetric_difference(target.facts)
        changed_pred = world.facts.symmetric_difference(pred.facts)
        scores['frame_errors'] += len(changed_pred - changed_true)
        scores['changed_true_positive'] += len(changed_pred & changed_true)
        scores['changed_predicted'] += len(changed_pred)
        scores['changed_expected'] += len(changed_true)
    p = scores['changed_true_positive'] / max(1, scores['changed_predicted'])
    r = scores['changed_true_positive'] / max(1, scores['changed_expected'])
    return {'split': split, 'examples': n, 'valid_acc': scores['valid_correct'] / n,
            'exact_state_acc': scores['exact_next_state'] / n,
            'noop_exact_state_acc': scores['noop_exact'] / n,
            'always_reject_valid_acc': scores['all_reject_valid_correct'] / n,
            'edit_precision': p, 'edit_recall': r,
            'edit_f1': 2*p*r/(p+r) if p+r else 0,
            'frame_errors_per_step': scores['frame_errors'] / n}


def rollout(model, split, length, n=20, seed=303):
    rng = random.Random(seed + length)
    exact_steps = 0
    final_exact = 0
    invalid = 0
    for _ in range(n):
        world, actions = episode(rng, split, length)
        truth, forecast = world, world.copy()
        for action in actions:
            truth, ok = oracle_step(truth, action)
            forecast, predicted_valid, _ = model.predict(forecast, action)
            exact_steps += int(truth.facts == forecast.facts)
            invalid += int(not predicted_valid)
        final_exact += int(truth.facts == forecast.facts)
    return {'split': split, 'rollout_length': length, 'episodes': n,
            'exact_steps_fraction': exact_steps / (n * length),
            'exact_final_state_fraction': final_exact / n,
            'predicted_invalid_fraction': invalid / (n * length)}


def counterfactual(model):
    world, _ = canonical_demo()
    # Syntactically identical state/action but *different provided rule*.
    facts = set(world.facts)
    facts.discard(Atom('at', ('RedKey', 'Hall')))
    facts.add(Atom('has', ('Anna', 'RedKey')))
    world_fits = world.with_facts(facts)
    world_powers = World(dict(world.entities), frozenset(facts), rules_for('powers'))
    act = Action('unlock', ('Anna', 'RedKey', 'NorthDoor', 'Hall'))
    oracle_a = oracle_step(world_fits, act)[1]
    oracle_b = oracle_step(world_powers, act)[1]
    neural_a = model.predict(world_fits, act)[1]
    neural_b = model.predict(world_powers, act)[1]
    return dict(oracle_fits=oracle_a, oracle_powers=oracle_b,
                model_fits=neural_a, model_powers=neural_b,
                passes=(neural_a == oracle_a and neural_b == oracle_b))


def run_all(model, n=60):
    data = {'one_step': [one_step(model, s, n) for s in ('train', 'swap', 'new')],
            'rollouts': [rollout(model, s, steps, max(5, n//4))
                         for s in ('train', 'swap', 'new') for steps in (1,2,4,8)],
            'counterfactual': counterfactual(model)}
    print(json.dumps(data, indent=2, ensure_ascii=False))
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', default='checkpoints/twm_jepa.pt')
    ap.add_argument('--n', type=int, default=60)
    ap.add_argument('--json', default='results/eval.json')
    args = ap.parse_args()
    model = load(args.checkpoint)
    results = run_all(model, n=args.n)
    from pathlib import Path
    path = Path(args.json)
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
