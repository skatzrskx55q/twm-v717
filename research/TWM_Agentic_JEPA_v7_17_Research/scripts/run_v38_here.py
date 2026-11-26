"""Local CPU demonstration. Synthetic environment is OUTSIDE the model.

The active policy issues an ExperimentRequest and does not execute it; this
example script plays the role of an external experimenter, calls toy_env.trial,
and feeds the measured Observation back to the policy.
"""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from twm_v38.model import load,extract,hypothesis_fit,HYPOTHESES
from twm_v38.active import ActiveSession
from twm_v38.data import generate


def main():
    model=load(ROOT/'checkpoints/twm_v38_multifactor.pt')
    environment=generate(389001,n_effects=7,chain_len=7)
    session=ActiveSession(model,environment.ctx,environment.passive())
    print('Actions use:',environment.action.args)
    print('Observed graph has',len(environment.entities),'entities; effect target:',environment.effects[0].args)
    print('Initially, multiple causal laws agree on passive observations.')
    for k in range(6):
        proposal=session.ask()
        if proposal is None:break
        print('Request experiment',k+1,proposal)
        # In a real deployment, an external physical API or human would
        # perform the experiment and return the observation.
        measured=environment.trial((proposal.action_attempted,proposal.context1,proposal.context2),400+k)
        session.observe(measured)
    decisions,ps=session.current()
    learned={atom:name for (op,atom),(name,prob) in decisions.items()}
    truth={atom:HYPOTHESES[label] for atom,label in zip(environment.effects,environment.labels)}
    print('Number of exactly identified effect mechanisms:',sum(learned.get(k)==v for k,v in truth.items()),'/',len(truth))
    ev=extract(session.observations,environment.ctx)
    print('Minimum grammar mismatch:',min(hypothesis_fit(ev).values()))
    print('This program is a synthetic DEMO; model inference does not import the hidden mechanism oracle.')

if __name__=='__main__':main()
