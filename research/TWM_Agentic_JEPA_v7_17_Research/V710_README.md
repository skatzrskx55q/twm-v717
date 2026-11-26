# Text World Model v7.10 Research

**Scope:** joint neural selection of simultaneously applicable resource changes and
contradictory relation writes. The manifesto remains unchanged. v7.10 does not
claim to solve general laws, physics or autonomous coherent world simulation.

## Architecture

- `twm_v710/model.py`: creates raw resource projections (from v7.9) and raw
  grouped relation-write descriptors for **every** subset of up to 8 proposed
  effects. A learned resource encoder + relation encoder + cross-network scores
  subsets jointly. Raw grouped keys are `(predicate, object_a, object_b)`;
  fact identity grouping is infrastructure, not a rule executor.
- `twm_v710/inference.py`: selects the highest learned subset energy, then uses
  the existing typed-effect serializer unchanged. There is NO symbolic
  constraint checking, oracle selection, stock clipping or write arbitration.
- `twm_v710/parent.py` / `load.py`: weights-only imports, no training/teacher.
- `twm_v710/train.py`: teacher labels are available ONLY for supervised training.
- `twm_v710/evaluate.py`: nine matched one-step suites, new priority-law
  counterfactuals, object permutations and unrepaired autonomous 45/90-step
  trajectories. Reports the number of transitions that truly changed the world.
- `twm_v710/summarize.py`: consolidate existing JSON results; no inference.

## Reproduction

Run these from the extracted ZIP project root:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q tests/test_v710.py
python -m twm_v710.evaluate --checkpoint checkpoints_v710/checkpoint_801.pt \
    --seed 10981000 --each 35 --episodes 8 --out /tmp/v710_audit_a.json
python -m twm_v710.evaluate --checkpoint checkpoints_v710/checkpoint_801.pt \
    --seed 11432000 --each 30 --episodes 10 --out /tmp/v710_audit_b.json
python -m twm_v710.summarize
```

Training from saved parent checkpoints (NOT required for inference):

```bash
python -m twm_v710.train --seed 801 --steps 420 --worlds 1600
python -m twm_v710.train --seed 802 --steps 420 --worlds 1600 \
    --parent-path checkpoints_v79/checkpoint_792.pt
python -m twm_v710.train --seed 803 --steps 420 --worlds 1600 --no-relations
```

Checkpoint 803 is an ablation: relations are blanked before neural scoring.
All three train logs and three saved checkpoint state dicts are retained.

## Main results

Audit A, 315 worlds: v7.10 seed 801 **285/315** (matched parent **251/315**),
seed 802 **275/315** (parent **245/315**), ablation 803 **254/315**
(parent **251/315**).

Audit B, 270 worlds: seed 801 **237/270** (parent **213/270**), seed 802
**220/270** (parent **192/270**), ablation 803 **216/270** (parent **213/270**).
Opposed relation writes on audit B: seed 801 **0**, seed 802 **0**, ablation
**22**, parent checkpoints **26** or **23**.

Autonomous 90-step audit B: seed 801 **4/10**, seed 802 **0/10**, ablation
**4/10**; parent models **4/10** or **1/10**. Across all ten episodes
only 40–44 reference transitions changed world state. No verified improvement
in active long-horizon simulation.

## Limitations

- Frozen neural proposer from previous versions; joint scorer is an added neural
  residual, NOT an independently trained general architecture from raw text.
- Typed declared effect arithmetic and relation-key grouping are infrastructure.
  The model does not learn arbitrary effects directly from words.
- Whole-subset enumeration is exponential, at most 8 proposals.
- Generated worlds are synthetically narrow, with supervised oracle labels.
- Additional v7.10 training used correct teacher-labeled standalone states,
  **not** a new v7.10 on-policy training procedure.
- Reliability of long self-generated trajectories remains unproven.

Detailed numeric results and negative findings: `results_v710/summary.json` and
`TWM_V710_Development_Report_RU.md`.
