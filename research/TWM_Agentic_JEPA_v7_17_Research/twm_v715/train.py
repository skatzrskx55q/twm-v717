"""Train the v7.15 interaction hypergraph on first-error and anchor examples.

The reference teacher is called only while mining labels and measuring held-out
results. Training inputs include first-error states and uncorrected predicted
states; inference never calls the teacher or repairs a transition.
"""
import argparse, json, random, time
from pathlib import Path
import torch
from torch.nn import functional as F
from twm_v77.world import reference_joint, write_joint
from twm_v711.dense_world import dense_template
from twm_v712.schedules import scheduled_world
from twm_v78.model import binary_masks
from .model import EffectInteractionEnergy


def record(model, world, hard=False):
    feats = model.features(world)
    loc = feats[6]
    gold = tuple(reference_joint(world))
    label = sum(1 << i for i, v in enumerate(loc) if v in set(gold))
    parent_scores = model.backbone.energies(*feats[:6])
    old_idx = int(parent_scores.argmax().item())
    masks = binary_masks(len(loc), parent_scores.device)
    predicted = tuple(loc[i] for i in range(len(loc)) if masks[old_idx, i] > .5)
    return tuple(feats[:6]) + (label, old_idx, bool(hard), predicted, gold)


def mine(model, seed=3400000, episodes=72, length=38,
         schedules=('scrambled', 'crossmix', 'phase'), amounts=(1, 2, 3)):
    anchors, hard_rows = [], []
    stats = {'episodes': episodes, 'first_errors': 0, 'anchor_states': 0,
             'hard_states': 0, 'omissions': 0, 'extras': 0,
             'first_steps': [], 'schedules': list(schedules), 'rollout_length': length}
    for ep in range(episodes):
        amount = amounts[ep % len(amounts)]
        schedule = schedules[(ep // len(amounts)) % len(schedules)]
        template = dense_template(seed + ep * 53, 'v715_training', amount)
        state = template.state
        for tick in range(length):
            world = scheduled_world(template, state, tick, schedule)
            row = record(model, world)
            gold = set(row[10]); predicted = set(row[9])
            goal = write_joint(world, tuple(gold))[:2]
            next_state, yes, diag = write_joint(world, row[9])
            wrong = (next_state, yes) != goal or diag['opposed_relations'] > 0
            if wrong:
                hard_rows.append(row[:8] + (True,) + row[9:])
                stats['omissions'] += int(bool(gold - predicted))
                stats['extras'] += int(bool(predicted - gold))
                stats['first_errors'] += 1
                stats['first_steps'].append(tick + 1)
                # Keep the learner's own state if serialization remains numeric.
                # The teacher labels the current wrong state; it never replaces it.
                if not diag['invalid_numeric']:
                    next_world = scheduled_world(template, next_state, tick + 1, schedule)
                    hard_rows.append(record(model, next_world, True))
                break
            if tick in (0, 1) or tick % 12 == 0:
                anchors.append(row)
            state = next_state
    stats['anchor_states'] = len(anchors)
    stats['hard_states'] = len(hard_rows)
    return hard_rows, anchors, stats


def exact(model, rows):
    with torch.no_grad():
        return sum(int(int(model.energies(*r[:6]).argmax().item()) == r[6]) for r in rows)


def fit(seed=851, parent_path='checkpoints_v714/checkpoint_842.pt', triples=True,
        mode='first_error', steps=100, episodes=72, length=38,
        out='checkpoints_v715', width=32):
    started = time.monotonic()
    torch.set_num_threads(1); torch.manual_seed(seed); random.seed(seed)
    model = EffectInteractionEnergy(parent_path, width=width, triples=triples)
    hard, anchors, meta = mine(model, seed * 4000, episodes, length)
    val_h, val_a, val_meta = mine(model, seed * 4000 + 170000,
                                  episodes=max(12, episodes // 5), length=max(24, length - 6))
    rng = random.Random(seed * 19)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=0.00065, weight_decay=0.00015)
    best_metric = -1; best_state = {k:v.detach().clone() for k,v in model.state_dict().items()}
    logs = []
    for step in range(steps):
        model.train(); opt.zero_grad(); total = 0.0
        for _ in range(4):
            use_hard = mode == 'first_error' and bool(hard) and rng.random() < .72
            row = rng.choice(hard if use_hard else anchors)
            scores = model.energies(*row[:6]); label, parent_idx = row[6], row[7]
            loss = F.cross_entropy(scores.unsqueeze(0), torch.tensor([label]))
            if mode == 'first_error' and row[8] and label != parent_idx:
                loss = loss + .65 * F.softplus(scores[parent_idx] - scores[label] + .6)
            (loss / 4).backward(); total += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(trainable, 2.0)
        opt.step()
        if step % 20 == 0 or step == steps - 1:
            model.eval(); vh = exact(model, val_h); va = exact(model, val_a)
            metric = vh + .15 * va
            logs.append({'step':step, 'val_hard':vh, 'val_hard_total':len(val_h),
                         'val_anchor':va, 'val_anchor_total':len(val_a),
                         'loss':round(total/4,5)})
            if metric > best_metric:
                best_metric = metric
                best_state = {k:v.detach().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best_state); model.eval()
    dest = Path(out); dest.mkdir(exist_ok=True, parents=True)
    checkpoint = dest / f'checkpoint_{seed}.pt'
    torch.save({'model':model.state_dict(), 'parent_path':parent_path,
                'width':width, 'triples':triples, 'seed':seed, 'mode':mode,
                'steps':steps}, checkpoint)
    report = {'seed':seed, 'parent_path':parent_path, 'triples':triples,
              'mode':mode, 'steps':steps, 'episodes':episodes, 'length':length,
              'training':meta, 'validation_data':val_meta, 'validation':logs,
              'best_validation_metric':best_metric,
              'seconds':round(time.monotonic()-started,2)}
    (dest / f'train_{seed}.json').write_text(json.dumps(report, indent=2))
    return model, report

if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,default=851)
    p.add_argument('--parent-path',default='checkpoints_v714/checkpoint_842.pt')
    p.add_argument('--triples',type=int,default=1)
    p.add_argument('--mode',choices=['first_error','control'],default='first_error')
    p.add_argument('--steps',type=int,default=100)
    p.add_argument('--episodes',type=int,default=72)
    a=p.parse_args()
    _,r=fit(a.seed,a.parent_path,bool(a.triples),a.mode,a.steps,a.episodes)
    print(json.dumps({k:v for k,v in r.items() if k not in ('validation',)},indent=2),flush=True)
