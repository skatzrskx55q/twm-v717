# Воспроизведение v7.11

```bash
export PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m twm_v711.train --seed 811 --steps 450 --episodes 40 --length 26
python -m twm_v711.evaluate --checkpoint checkpoints_v711/checkpoint_811.pt --seed 940000 --episodes 8 --each 12 --out results_v711/reproduce_811.json
pytest -q tests/test_v711.py
```

Главный отрицательный контроль: `results_v711/audit_schedule_ood_811.json`. Полные результаты в `results_v711/summary.json`.
