# v7.12 experimental schedule generalization

Run `python -m twm_v712.train --seed 821` and `python -m twm_v712.audit --checkpoint checkpoints_v712/checkpoint_821.pt --episodes 2 --out results_v712/reproduction.json` from project root. `model.py` and `inference.py` do not invoke the reference oracle; `train.py`, `evaluate.py` and `audit.py` may use the reference for labels and scoring only.
