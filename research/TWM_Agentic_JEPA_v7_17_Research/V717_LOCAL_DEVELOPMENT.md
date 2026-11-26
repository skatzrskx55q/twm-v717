# v7.17 development log

- Four checkpoints: 871 (graph, parent 811), 872 (graph, parent 812), 873 (graph ablation, parent 811), 874 (parent-distribution preservation).
- Training seeds: 871–874. Held-out world seeds: 9171000 and 9271000. No held-out world states used in training or checkpoint selection.
- Zero-initialized residual equals parent exactly.
- Two independently seeded audits on standard/scrambled_ood/blockmix/alternate trajectories and six static-world scenarios.
- Both audits: all v7.17 variants 0/5 full episodes on 90-step scrambled OOD. Graph does not improve long-horizon transfer.
- Main pytest: 1308 passed, 1 expected xfail. Original third-party baseline not included.
