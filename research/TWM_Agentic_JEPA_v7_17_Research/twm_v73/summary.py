"""Collate completed audits. No benchmark scores are stored as constants."""
import argparse,json
from pathlib import Path

def summarize(directory):
    d=Path(directory)
    names=('parent721','parent722','731','732','733','734')
    results={'version':'7.3','evaluation_1':{'seed':97300,'group_size':100,'episodes_per_setting':12},
             'evaluation_2':{'seed':98421,'group_size':80,'episodes_per_setting':8},'models':{},'architecture_limits':[
             'law syntax and binary fact membership are indexed by deterministic adapter',
             'neural message passing does not establish a persistent latent world memory',
             'N*N dense edge scores inside the neural model, O(N^2) complexity',
             'typed output decoder applies known amount; no neural general arithmetic',
             'only 2 free effect roles, 2-4 Boolean conjunctions, three quantity modes',
             'no proof of transfer to unseen operators or real-world domains']}
    for name in names:
        item={}
        for suite,path in (('evaluation_1',d/f'audit_{name}.json'),('evaluation_2',d/f'audit_second_{name}.json')):
            if path.exists():
                content=json.loads(path.read_text())
                item[suite]={'correct_states':sum(v['exact_state_event'] for v in content['groups'].values()),
                             'total_states':sum(v['worlds'] for v in content['groups'].values()),
                             'invalid_one_step_states':sum(v['invalid_states'] for v in content['groups'].values()),
                             'counterfactual':content['counterfactual'],
                             'renaming':content['renaming'],
                             'histories':content['histories']}
        results['models'][name]=item
    for name in ('731','732','734'):
        results['models'][name]['no_message_ablation']={}
        for suite,path in (('evaluation_1',d/f'ablation_no_message_{name}.json'),('evaluation_2',d/f'audit_second_{name}_ablate.json')):
            if path.exists():
                item=json.loads(path.read_text())
                results['models'][name]['no_message_ablation'][suite]={
                    'correct_states':sum(v['exact_state_event'] for v in item['groups'].values()),
                    'total_states':sum(v['worlds'] for v in item['groups'].values()),
                    'histories':item['histories']}
    return results

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--results',default='results_v73');a=p.parse_args()
    r=summarize(a.results)
    (Path(a.results)/'summary.json').write_text(json.dumps(r,ensure_ascii=False,indent=2))
    print('Saved',Path(a.results)/'summary.json')
