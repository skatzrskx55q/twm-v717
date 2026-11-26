"""Fully local demonstration. Synthetic examples are script-only, never inference imports."""
from __future__ import annotations
import random,torch,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from twm_v32.data import make_trial
from twm_v32.model import load

def main():
    torch.set_num_threads(1)
    model=load('checkpoints',confidence=.75)
    for label in ('matched','stable','foreign','without_tag','mixed_sources','no_control'):
        t=make_trial(random.Random(32712),label,5)
        out=model.predict(t.world,t.action,t.observations)
        match='N/A: outcome not identifiable' if t.truth is None else str(out.state.facts==t.truth.facts)
        print(f'{label:16s} status={out.status:24s} truth_match={match}  gate={out.audit.get("gate_decision")}')

if __name__=='__main__':main()
