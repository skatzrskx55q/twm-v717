# TWM v7.8 Research — neural full-subset energies

This is a research branch over **v7.7 seed 773**, not a new universal world simulator.

`JointSetEnergy` predicts ONE entire **set of simultaneously committed law effects** using learned individual, pairwise and global neural energy terms, and maximization over an exhaustive set of possible subsets (currently at most eight proposals). The search itself is not a legality check or a symbolic priority oracle. Candidate bindings and typed write-back still come from the preserved earlier representation. Inferential outputs can violate physical limits and are not repaired.

- 781/782: separately trained full interaction energy checkpoints.
- 783: control model without pairwise energy terms, but retaining the learned global set energy.
- Main audit: 386/540 (781), 376/540 (782), and 372/540 (783) complete states against **339/540 v7.7** on exactly the same worlds.
- Independent audit: 247/360, 248/360, 250/360 respectively, against **224/360** parent.
- Long histories: mostly fail, including resource violations. Do not claim long-horizon autonomy.
- Detailed tests and machine results in `tests/test_v78.py` and `results_v78/`.

Commands:

```bash
export PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m twm_v78.evaluate --checkpoint checkpoints_v78/checkpoint_781.pt --seed 9900000 --each 60 --rollouts 12 --out /tmp/v78_replay.json
python -m pytest -q tests/test_v78.py
```

See `TWM_V78_Development_Report_RU.md` for all metrics, ablations and constraints. Earlier releases and the concept manifesto remain unchanged.
