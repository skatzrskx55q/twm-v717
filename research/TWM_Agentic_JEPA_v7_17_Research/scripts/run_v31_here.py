#!/usr/bin/env python3
"""CPU-only standalone v3.1 demonstration. All oracle/truth is test-side only."""
from pathlib import Path
import os,sys,json,random
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.chdir(ROOT)
from twm_v31.data import make_mixed_trial  # demo data, NOT inference
from twm_v31.hybrid import load

if __name__=='__main__':
    torch.set_num_threads(1)
    t=make_mixed_trial(random.Random(31001),depth=7)
    model=load()
    out=model.predict(t.world,t.action,t.observations,mode='partial')
    result=dict(status=out.status,valid=out.valid,
                exact=out.state.facts==t.truth.facts,
                facts_before=len(t.world.facts),facts_after=len(out.state.facts),
                added=[str(x) for x in sorted(out.added)],
                removed=[str(x) for x in sorted(out.removed)],
                audit=out.audit)
    print(json.dumps(result,ensure_ascii=False,indent=2))
