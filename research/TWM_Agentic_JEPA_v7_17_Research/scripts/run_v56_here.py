"""Run v5.6 from the project root; oracle imported only to DISPLAY assessment."""
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from twm_v56.model import FinalFactModel
from twm_v56.pair_scenarios import mixed_eight_step_story
from twm_v56.pair_inference import mixed_rollout


def main():
    torch.set_num_threads(1)
    model=FinalFactModel()
    model.load_state_dict(torch.load('checkpoints/v56_seed60.pt',weights_only=True,
                                     map_location='cpu')['state_dict'])
    model.eval()
    w,acts=mixed_eight_step_story()
    states=mixed_rollout(model,w,acts)
    print(json.dumps({'version':'5.6 research','initial_facts':len(w.facts),
        'steps':[{'action':str(a),'fact_count':len(s.facts),
                  'added':[str(x) for x in sorted(s.facts-(w.facts if i==0 else states[i-1].facts))],
                  'removed':[str(x) for x in sorted((w.facts if i==0 else states[i-1].facts)-s.facts)]}
                 for i,(a,s) in enumerate(zip(acts,states))]},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
