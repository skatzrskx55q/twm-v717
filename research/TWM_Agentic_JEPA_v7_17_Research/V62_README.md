# TWM v6.2 Research

Research branch for **learned quantitative sign + scalar magnitude + event outcome** on top of the unchanged v6.1 archive. Not yet an integrated neural relational world model. Conceptual manifesto v1.0 has not changed.

## Run

```bash
cd TWM_Agentic_JEPA_v6_2_Research
export PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m twm_v62.evaluate --checkpoints checkpoints_v62/scalar_seed81.pt checkpoints_v62/scalar_seed82.pt checkpoints_v62/scalar_seed83.pt --out results_v62/recomputed_holdout.json
pytest -q tests/test_v62.py
```

Training is reproducible via `python -m twm_v62.train --seed 81 --worlds 34000 --epochs 18`, though exact wall time and floating-point results may vary with environment. Epoch-level provenance for seed82 is incomplete after an interrupted run; stored checkpoint is valid and audited. Seed83 used 16,000 worlds / 15 epochs. Training 1–5; OOD evaluation uses held-out quantity 6.

**Independent summary:** `results_v62/summary.json`, full narrative `V62_LOCAL_DEVELOPMENT.md`, and original holdout results `results_v62/*.json`.

**Known failure:** targeted replay and boundary fine-tuning did not improve the held-out test or autonomous rollouts. All weights and failure metrics are preserved.

**Regression honesty:** 905 passing tests rerun, one expected failure, 111 very expensive legacy v5.7 cases not completed in this execution. All 1003 v6.1 files were checked unchanged against the previous ZIP.
