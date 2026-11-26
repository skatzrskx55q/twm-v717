"""Aggregate saved held-out JSON; performs no simulations or inference."""
from pathlib import Path
import json


def main():
    root=Path(__file__).resolve().parents[1]
    result=dict(version='7.10',status='research',hypothesis='joint learned energy of raw numeric + relational subset projections',
        baseline='v7.9 checkpoint 791 or 792 matched to v7.10 parent',
        teacher_inference=False,programmatic_repair=False,max_exhaustive_proposals=8,
        train_seeds=[801,802,803],relation_ablation=803,
        training_amounts='1..3',audits={})
    for letter in 'ab':
        result['audits'][letter]={}
        for seed in (801,802,803):
            raw=json.loads((root/'results_v710'/f'audit_{letter}_{seed}.json').read_text())
            suites=raw['world_suites']; r=dict(
                worlds=sum(x['worlds'] for x in suites.values()),
                exact=sum(x['exact'] for x in suites.values()),
                parent_exact=sum(x['baseline_exact'] for x in suites.values()),
                invalid_numeric=sum(x['invalid_numeric'] for x in suites.values()),
                parent_invalid_numeric=sum(x['baseline_invalid_numeric'] for x in suites.values()),
                opposed_relations=sum(x['opposed_relations'] for x in suites.values()),
                parent_opposed_relations=sum(x['baseline_opposed_relations'] for x in suites.values()),
                joint_reference=sum(x['joint_reference'] for x in suites.values()),
                joint_exact=sum(x['joint_exact'] for x in suites.values()),
                counterfactual=raw['counterfactual'],permutation=raw['permutation'],
                suites={k:dict(exact=v['exact'],baseline=v['baseline_exact'],worlds=v['worlds'],
                    opposed=v['opposed_relations']) for k,v in suites.items()},
                autonomous={})
            for duration,item in raw['autonomous'].items():
                r['autonomous'][duration]={kind:{k:v for k,v in d.items() if k!='details'} for kind,d in item.items()}
            result['audits'][letter][str(seed)]=r
    result['regression']=dict(passed=1215,expected_xfail=1,scope='tests/',
        groups=dict(A=443,B=151,C=167,D=118,E=336),
        note='All disjoint groups completed; original_agentic_jepa third-party tests not included.')
    result['limitations']=['fixed typed decoder', 'not general natural-language rule execution',
        'exhaustive exponential 2^n search n<=8','few actual changes in 90-step rollouts',
        'no evidence of improved long-horizon autonomy across seeds',
        'frozen parent neural candidates; name-based grouping still infrastructure']
    output=root/'results_v710'/'summary.json';output.write_text(json.dumps(result,indent=2,ensure_ascii=False))
    print(output)
    for group in 'ab':
        for seed in (801,802,803):
            r=result['audits'][group][str(seed)]
            print(group,seed,f"{r['exact']}/{r['worlds']}",f"parent={r['parent_exact']}",
                  f"opp={r['opposed_relations']} parentopp={r['parent_opposed_relations']}")

if __name__=='__main__':main()
