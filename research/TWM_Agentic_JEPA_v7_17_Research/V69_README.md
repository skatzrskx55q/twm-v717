# TWM v6.9 Research

Research release only. Multi-step differentiable straight-through rollout training, matched teacher-forced control, strict independent held-out audit. **Negative autonomous-result.** v6.5 checkpoints remain recommended research baseline; previous releases retained unchanged.

From the repository root (Python and PyTorch available):

```bash
PYTHONPATH=. python -m twm_v69.train --seed 691 --arm bptt --episodes 80 --epochs 2 --horizon 4
PYTHONPATH=. python -m twm_v69.train --seed 691 --arm teacher_forced --episodes 80 --epochs 2 --horizon 4
PYTHONPATH=. python -m twm_v69.train --seed 692 --arm bptt --episodes 80 --epochs 2 --horizon 4 --parent checkpoints_v65/joint_mixed_seed655.pt
PYTHONPATH=. python -m twm_v69.train --seed 692 --arm teacher_forced --episodes 80 --epochs 2 --horizon 4 --parent checkpoints_v65/joint_mixed_seed655.pt
PYTHONPATH=. python -m twm_v69.audit
PYTHONPATH=. pytest -q tests/test_v69.py
```

For all results, data separation, methods and limitations, read `V69_LOCAL_DEVELOPMENT.md`. The runtime inference module stays `twm_v63.inference.predict` with no oracle, no posthoc resource clamp, and explicit structured world facts. Four-step BPTT training does not imply reliable 45/90-step autonomous simulation.
