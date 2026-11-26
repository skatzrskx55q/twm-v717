"""Reproducible demo: external world provides 24 measured support transitions;
held-out queries are evaluated but never used to fit the neural world model.
"""
import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from twm_v50.train import load
from twm_v50.representation import encode_graphs
from twm_v51.adaptive import LocalFineTunedWorldModel
from twm_v51.experiments import world_views


def main():
    torch.set_num_threads(1)
    pretrained, meta=load(ROOT/'checkpoints'/'jepa.pt')
    support, queries=world_views(871000,law='set',support_count=24,query_count=12)
    adaptation=LocalFineTunedWorldModel(pretrained,threshold=meta['threshold'],seed=871000)
    print('TWM v5.1 | one graph, new physical law, 24 external demonstration transitions')
    print('Inference receives neither the law label nor a simulator.')
    for current, measured_next in support:
        adaptation.observe(current,measured_next)
    fit_result=adaptation.fit(steps=35)
    frozen=adapted=0
    examples=[]
    for current,truth in queries:
        f,e,_,_,mask=encode_graphs([(current,current.bits)])
        before,_=pretrained.predict_bits(f,e,mask,threshold=meta['threshold'])
        old_prediction=tuple(int(x) for x in before[0,:len(current.bits)].tolist())
        prediction,_=adaptation.predict(current)
        frozen+=old_prediction==truth
        adapted+=prediction.bits==truth
        examples.append({'before':list(current.bits),'action':list(current.action),
                         'after_truth_eval_only':list(truth),
                         'frozen_correct':old_prediction==truth,
                         'adapted_correct':prediction.bits==truth})
    report={'support_observations':len(support),'heldout_queries':len(queries),
            'frozen_exact':frozen,'adapted_exact':adapted,'fit':fit_result,
            'examples':examples}
    (ROOT/'results_v51').mkdir(exist_ok=True)
    (ROOT/'results_v51'/'example_session.json').write_text(json.dumps(report,indent=2))
    adaptation.save(ROOT/'checkpoints'/'v51_example_set_world.pt')
    reconstructed=LocalFineTunedWorldModel.load(pretrained,ROOT/'checkpoints'/'v51_example_set_world.pt')
    assert reconstructed.predict(queries[0][0])[0].bits==adaptation.predict(queries[0][0])[0].bits
    print('Frozen:',frozen,'/',len(queries))
    print('Locally fine-tuned:',adapted,'/',len(queries))
    print('Saved local adaptation checkpoint and JSON demo trace.')
    return report

if __name__=='__main__':
    main()
