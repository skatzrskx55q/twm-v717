"""Loaded-weights demo with NO ground-truth simulator called at inference."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from twm.schema import Atom, World
from twm_v53.model import AddressSelector
from twm_v53.inference import predict, rollout
from twm_v53.scenarios import seven_action_story


def main():
    root=Path(__file__).resolve().parents[1]
    ckpt=torch.load(root/'checkpoints/v53_address_selector.pt',map_location='cpu',weights_only=True)
    model=AddressSelector(**ckpt['config'])
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    initial, actions=seven_action_story()
    print('TWM v5.3 | neural address selection; 7 autonomous actions')
    previous=initial
    for n, (action,state) in enumerate(zip(actions,rollout(model,initial,actions)),1):
        print(f'{n}. {action.name}{action.args} -> '
              f'changes={sorted(previous.facts ^ state.facts)}, '
              f'north_locked={Atom("locked",("north",)) in state.facts}, '
              f'west_locked={Atom("locked",("west",)) in state.facts}')
        previous=state


if __name__=='__main__':
    main()
