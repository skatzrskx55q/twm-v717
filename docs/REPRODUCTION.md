# Reproduction guide

1. Follow installation in [README](../README.md). CPU only was tested in the release preparation environment.
2. `python verify_integrity.py` checks the byte-level hashes of distributed source artifacts without ML dependencies.
3. `python run.py check` invokes: `python -m pytest -q -p no:cacheprovider tests/test_v717.py` in `research/TWM_Agentic_JEPA_v7_17_Research`. Exit code is propagated, including failures.
4. `python run.py --keep ../experiment demo` invokes: `python -m twm_v717.evaluate --seed 9171000 --episodes 5 --statics 12 --out results_v717/reproduced_A.json`. The copied data and output remain in `../experiment`. Consult original README before long runs.
5. Training / extended experiment: `See V717_README.md and twm_v717/train.py / См. V717_README.md и twm_v717/train.py`. Execute in a separate copied tree, preserve originals, and read the historical protocol and unlock rules. Do not tune using the released EXAM labels. Bash commands may require Linux/WSL.

## Metric definitions
All new checkpoints: 0/5 exact scrambled H90 in both audits; seed 871 familiar H90 2/5 and 3/5 vs parent 5/5. Interpret H90/H16 and exact final state versus full trajectory using the native protocol, not as a shared benchmark. NLL is lower-is-better. Read the original source reports for the denominators and negative controls.

## Fresh preparation check
`PASS`. Raw log is in `../validation/current_check.log`. The current check is not full end-to-end retraining, and `demo` is a documented native entry point, not necessarily newly executed in full during preparation.
