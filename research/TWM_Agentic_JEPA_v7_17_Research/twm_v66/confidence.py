"""Learned uncertainty reporting for TWM. Does not change world transitions.

At inference the calibrator only sees neural output distributions and observed
input dimensions. Its labels use a reference simulator ONLY during training
and offline audit. Confidence is not a physics check or guaranteed correctness.
"""
from pathlib import Path
import json
import numpy as np
import torch
from torch import nn
from twm_v61.world import read_features
from twm_v63.inference import pair_arrays,predict

FEATURES=(
    'event_entropy','event_uncertainty','sign_entropy_avg',
    'sign_uncertainty_max','sign_nonzero_sum','magnitude_noninteger_mean',
    'edge_entropy_avg','edge_uncertainty_max','edge_edits_predicted',
    'edge_edits_mass','edge_entropy_max','n_objects_scaled',
    'action_amount_scaled','numeric_fraction_ambiguous','edge_fraction_ambiguous',
)

def h(prob):
    return float(-(prob*np.log(np.maximum(prob,1e-9))).sum(axis=-1).mean())

def extract(model,world,action,law):
    model.eval()
    dev=next(model.parameters()).device
    with torch.no_grad():
        slots=torch.from_numpy(read_features(world,action,law.numeric)).to(dev)
        sign,mag=model.numeric_outputs(slots)
        event=model.event_logits(slots[action.actor:action.actor+1])
        idx,extra,pairs=pair_arrays(world,action,law)
        edge=model.edge_logits(slots,torch.from_numpy(idx).to(dev),torch.from_numpy(extra).to(dev))
        ps=sign.softmax(-1).cpu().numpy(); pe=event.softmax(-1).cpu().numpy()
        pr=edge.softmax(-1).cpu().numpy()
        mg=mag.cpu().numpy();maxe=pr.max(-1);maxs=ps.max(-1)
        en=(-pr*np.log(np.maximum(pr,1e-9))).sum(-1)
        return np.array([
            h(pe),float(1-pe.max()),h(ps),float((1-maxs).max()),
            float(ps[:,0].sum()+ps[:,2].sum()),
            float(np.abs(mg-np.round(mg)).mean()),h(pr),float((1-maxe).max()),
            float(np.count_nonzero(pr.argmax(-1))),float(pr[:,1:].sum()),
            float(en.max()),len(world.stocks)/100.,action.amount/6.,
            float(np.mean(maxs<0.95)),float(np.mean(maxe<0.95)),
        ],dtype=np.float32)

class RiskHead(nn.Module):
    def __init__(self,dim=len(FEATURES)):
        super().__init__();self.net=nn.Sequential(nn.Linear(dim,24),nn.Tanh(),nn.Linear(24,1))
    def forward(self,x):return self.net(x).squeeze(-1)

class RiskEstimator:
    def __init__(self,head,mean,std):
        self.head=head.eval();self.mean=np.array(mean,dtype=np.float32);self.std=np.array(std,dtype=np.float32)
    @torch.no_grad()
    def risk(self,model,world,action,law):
        x=(extract(model,world,action,law)-self.mean)/self.std
        return float(torch.sigmoid(self.head(torch.from_numpy(x).view(1,-1))).item())

def load_risk(path):
    data=torch.load(path,map_location='cpu',weights_only=True)
    head=RiskHead();head.load_state_dict(data['state_dict'])
    return RiskEstimator(head,data['mean'],data['std'])

def neural_forecast_with_risk(model,world,action,law,estimator):
    """Return raw neural forecast UNCHANGED plus separately estimated error risk."""
    estimate=estimator.risk(model,world,action,law)
    return {'world':predict(model,world,action,law),'error_risk_score':estimate}

