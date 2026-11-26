# Text World Model v7.9 Research

**Purpose:** Follow the approved manifesto without revising it. This version
trains a neural energy correction to the v7.8 whole-subset model. The new critic
processes the aggregate *declared resource changes* of a selected subset over
**all world objects** and learns to rank full sets of interacting effects.

**Outcome:** Repeatable improvement on held-out one-step complete-world accuracy
and resource violations with two independent training seeds; partial improvement
in autonomous rollouts. Relation-edit opposition becomes **more frequent**, so
this does NOT close the joint resource/relationship-consistency milestone.

## Architecture / boundary

- `twm_v79/model.py`: frozen v7.8 parent; shared MLP over per-object stock,
  capacity, total proposed debits/credits, raw projected stock, subset count;
  pooled numeric energy correction plus v7.8 neural set energy.
- `twm_v79/inference.py`: neural argmax followed by typed serialization; no
  oracle, no numeric bound checks, no clipping, no conflict resolution.
- `twm_v79/train.py`: oracle labels are training-only. On-policy examples are
  labeled from the *model's actual predicted state* and are abandoned if that
  state is numerically invalid; no correct state is silently spliced in.
- `twm_v79/evaluate.py`: matched held-out new worlds, laws, permutation,
  counterfactual priority and 45/90-step autonomous episodes.
- `twm_v79/summarize.py`: read stored JSON results; no teacher evaluation here.

## Reproduce (run from this archive's root)

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q tests/test_v79.py
python -m twm_v79.evaluate --checkpoint checkpoints_v79/checkpoint_791.pt --seed 9800000 --each 35 --rollouts 5 --out /tmp/twm_v79_audit.json
python -m twm_v79.evaluate --checkpoint checkpoints_v79/checkpoint_791.pt --seed 9970000 --each 30 --rollouts 6 --out /tmp/twm_v79_independent.json
python -m twm_v79.summarize
```

For new training runs:

```bash
python -m twm_v79.train --seed 791 --steps 470 --worlds 1500
python -m twm_v79.train --seed 792 --steps 470 --worlds 1500
python -m twm_v79.train --seed 793 --steps 470 --worlds 1500 --no-aggregate
```

**Limitations:** the decoder still uses typed declared-effect arithmetic; this
is *not* a learned general arithmetic physics model. The candidate proposer
comes from earlier frozen neural checkpoints; set search remains exponential,
limited to 8; synthetic laws and oracle priority policy are limited. Long
rollouts have few active changes relative to their 90-step horizon. Abilities
of previous versions are preserved, not all combined into a general model.

Detailed results and negative controls: `TWM_V79_Development_Report_RU.md`
and `results_v79/summary.json`.
