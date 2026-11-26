"""Production-side load & inference wiring with NO train/data/oracle imports."""
from pathlib import Path
import torch
from twm_v41.model import NeuralCompositionalPredictor
from .uncertainty import ReliabilityHead,SplitConformal,ExperienceGuard,assess_with_guard


def load_base(path):
    ckpt=torch.load(Path(path),map_location='cpu',weights_only=True)
    base=NeuralCompositionalPredictor()
    base.load_state_dict(ckpt['state_dict'])
    return base.eval()


def load_v42(path):
    ckpt=torch.load(Path(path),map_location='cpu',weights_only=True)
    head=ReliabilityHead()
    head.load_state_dict(ckpt['state_dict'])
    conformal=SplitConformal(**ckpt['learned_conformal'])
    guard=ExperienceGuard(**ckpt['experience_guard'])
    return head.eval(),conformal,guard


def propose(base_ckpt,v42_ckpt,X,y,mask,q,n):
    """No ground-truth label, world transition function or simulator access."""
    base=load_base(base_ckpt)
    head,conformal,guard=load_v42(v42_ckpt)
    return assess_with_guard(base,head,conformal,guard,X,y,mask,q,n)
