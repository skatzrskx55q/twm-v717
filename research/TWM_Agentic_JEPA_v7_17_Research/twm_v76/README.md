# TWM v7.6 — learned single-winner multi-law arbitration

## Scope

This is a deliberately restricted benchmark: **each tick may commit at most
one law**. Multiple applicable laws compete by declared integer priority. A
single winner's typed numeric and relational effect is applied. The system
DOES NOT implement concurrent execution of independent laws, mutual
constraints, learned effect addressing, arbitrary natural-language law
parsing, or latent history.

- `world.py`: synthetic reference and generator; `reference_winner`,
  `reference_transition`, `truth` and `numeric_legal` are **training/evaluation only**.
- `model.py`: frozen v7.5 compositional neural model plus newly trained global
  arbitration scorer and an explicit learned no-op alternative.
- `inference.py`: selects one proposal by neural argmax; effect write-back is a
  syntax-level typed transformation; no oracle, legal check, or stock clamp.
- `train.py`: cached candidate representations, teacher labels, training.
- `evaluate.py`: independent 600-case suite, priority counterfactuals,
  same-pair opposing effects, renaming and uncorrected rollouts.

## Run from archive root

```sh
python -m twm_v76.evaluate --checkpoint checkpoints_v76/checkpoint_762.pt --out /tmp/v76_audit.json
python -m pytest -q tests/test_v76.py
python -m twm_v76.train --seed 764 --steps 750 --worlds 850 --out /tmp/v76_train
```

`checkpoint_761.pt` is an initial saturating priority-head experiment; `762`
and `763` use a learned unsaturated linear priority score. Seed 763 was
trained with the independent v7.5 `checkpoint_752.pt` base.

## Interpretation

The neural system can improve selection over a naive priority-threshold
baseline on this family, but reliability on true opposing effects and
new operator meanings is insufficient. Rollouts may end due to physical
invalidity and NEVER have stock values programmatically corrected.
