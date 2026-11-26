"""Neural full-world transition; no oracle, effect programs or stock clamping.

Numerical and event outputs remain those of the frozen base. For every candidate
relation address, the trained neural head predicts preserve/add/remove. The set
materialization is a representation decoder, not a semantic rules engine.
"""
from twm_v63.inference import predict as _joint_predict

def predict(model,world,action,law,return_details=False):
    return _joint_predict(model,world,action,law,return_details=return_details)
