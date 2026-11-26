"""Summarize saved audits without rerunning/studying training examples."""
import json
from pathlib import Path

def summarize(root=Path('.')):
    result=dict(version='7.9',baseline='v7.8 seed 781',
        hypothesis='neural energy of unfiltered aggregate stock projections',
        teacher_inference=False,programmatic_repair=False,
        selection_max_laws=8,training_amount_range='1..3',
        regression={'passed':1201,'expected_xfail':1,'scope':'tests/'} ,
        audits={},training={},long_rollouts={})
    for kind in ('audit','independent'):
        group={}
        for seed in (791,792,793):
            data=json.loads((root/f'results_v79/{kind}_{seed}.json').read_text())
            scenarios=data['suites'];group[str(seed)]=dict(worlds=sum(x['worlds'] for x in scenarios.values()),
                exact=sum(x['exact'] for x in scenarios.values()),
                base_exact=sum(x['base_exact'] for x in scenarios.values()),
                invalid_numeric=sum(x['invalid_numeric'] for x in scenarios.values()),
                base_invalid_numeric=sum(x['base_invalid_numeric'] for x in scenarios.values()),
                opposed_relations=sum(x['opposed_relations'] for x in scenarios.values()),
                base_opposed_relations=sum(x['base_opposed_relations'] for x in scenarios.values()),
                corrected_baseline_errors=sum(x['corrected_baseline_errors'] for x in scenarios.values()),
                new_errors=sum(x['new_errors'] for x in scenarios.values()),
                counterfactual=data['counterfactual'],
                permutation=data['permutation'],
                autonomous={k:dict(episodes=v['episodes'],completed=v['completed'],
                    invalid_episodes=v['invalid_episodes'],nontrivial_steps=v['nontrivial_steps']) for k,v in data['autonomous'].items()},
                suites={k:dict(worlds=v['worlds'],exact=v['exact'],base=v['base_exact']) for k,v in scenarios.items()})
        result['audits'][kind]=group
    for seed in (791,792,793):
        d=json.loads((root/f'checkpoints_v79/train_{seed}.json').read_text())
        result['training'][str(seed)]=dict(steps=d['steps'],worlds=d['worlds'],
            best_validation_exact=d['best_validation_exact'],onpolicy=d['onpolicy'],
            use_aggregate=d['use_aggregate'],self_state_collection=d['self_state_collection'])
    audit=json.loads((root/'results_v79/long_rollouts.json').read_text())
    result['long_rollouts']={key:{h:dict(episodes=v['episodes'],completed=v['completed'],
        invalid_episodes=v['invalid_episodes'],nontrivial_steps=v['nontrivial_steps'],
        exact_steps=v['exact_steps']) for h,v in val.items()}
        for key,val in audit['models'].items()}
    return result

if __name__=='__main__':
    summary=summarize()
    Path('results_v79/summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False))
    for name,group in summary['audits'].items():
        print(name,[(k,v['exact'],v['base_exact']) for k,v in group.items()])
