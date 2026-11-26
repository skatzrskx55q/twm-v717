# TWM v7.14 — first-divergence diagnostics and targeted neural subset ranking

**Research status:** the first-error attribution mechanism works, but **robust transfer to unseen law-order schedules is NOT achieved**. The primary TWM research model remains v7.11. This package keeps every file of v7.13 unchanged.

## What is new

- `twm_v714/diagnostics.py`: teacher-only identification of the first wrong full-world transition in a self-consistent uncorrected rollout. Counts spurious vs missing neural-selected effects, invalid stocks, and opposite relation writes.
- `twm_v714/model.py`, `inference.py`: zero-initialized subset-scoring residual over the frozen v7.11 model, using per-proposal and joint resource/relation descriptors. All acceptance and conflict decisions remain neural; typed writes never repair invalid predictions.
- `twm_v714/train.py`: first-error mining, contrastive ranking of the reference subset over the predicted wrong subset, plus familiar prefix examples. An anchor-only training control is included.
- `twm_v714/evaluate.py`: held-out first-error and full-history audit, static-world audit, and reference activity accounting.

## Reproduction

From the project root with PyTorch and pytest installed:

```bash
PYTHONPATH=. OMP_NUM_THREADS=1 python -m twm_v714.evaluate --checkpoint checkpoints_v714/checkpoint_842.pt --seed 3250000 --episodes 6 --static-per-scenario 16 --out /tmp/v714_A.json
PYTHONPATH=. OMP_NUM_THREADS=1 python -m twm_v714.evaluate --checkpoint checkpoints_v714/checkpoint_842.pt --seed 3350000 --episodes 4 --static-per-scenario 12 --out /tmp/v714_B.json
PYTHONPATH=. OMP_NUM_THREADS=1 python -m twm_v714.train --seed 842 --steps 260 --episodes 140
PYTHONPATH=. OMP_NUM_THREADS=1 pytest -q tests/test_v714.py
```

Re-training checkpoint 844 requires `--parent-path checkpoints_v711/checkpoint_812.pt`.

See `V714_LOCAL_DEVELOPMENT.md`, `results_v714/summary.json` and `TWM_V714_Development_Report_RU.md` for the full method, experimental limits, and retained negative results.
