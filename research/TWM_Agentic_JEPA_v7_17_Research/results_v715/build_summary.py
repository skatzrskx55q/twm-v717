import json, pathlib
R=pathlib.Path('results_v715'); C=pathlib.Path('checkpoints_v715')
models={}
for seed in (851,852,853,854):
    train=json.loads((C/f'train_{seed}.json').read_text())
    audits={}
    for suffix in ('A','B'):
        p=R/f'audit_{seed}_{suffix}.json'
        if p.exists():
            d=json.loads(p.read_text())
            audits[suffix]={
                'seed':d['seed'],
                'schedules':{k:{'complete':v['model']['complete'],'parent_complete':v['parent']['complete'],
                                'reference_change_density':v['reference_change_density'],
                                'model_first_error_mean':v['model']['first_error_mean'],
                                'parent_first_error_mean':v['parent']['first_error_mean']}
                             for k,v in d['schedules'].items()},
                'static_correct':sum(v['model'] for v in d['static'].values()),
                'static_parent_correct':sum(v['parent'] for v in d['static'].values()),
                'static_total':sum(v['total'] for v in d['static'].values())}
    models[str(seed)]={'parent_checkpoint':train['parent_path'],'triples':train['triples'],
                       'mode':train['mode'],'steps':train['steps'],'episodes':train['episodes'],
                       'rollout_length':train['length'],'training_first_errors':train['training']['first_errors'],
                       'training_anchor_states':train['training']['anchor_states'],
                       'training_hard_states':train['training']['hard_states'],
                       'training_omission_cases':train['training']['omissions'],
                       'training_extra_cases':train['training']['extras'],
                       'best_validation_metric':train['best_validation_metric'],
                       'training_seconds':train['seconds'],'audits':audits}
perm=json.loads((R/'permutation_equivariance.json').read_text())
summary={
 'release':'TWM v7.15 Research',
 'research_question':'Do explicit learned triple-effect interactions improve transfer to unseen active law sequences?',
 'result':'No robust improvement confirmed. One isolated blockmix success was not replicated; scrambled active sequences remain 0/3 complete in both audits.',
 'inference_boundary':{'reference_teacher_called_at_inference':False,'programmatic_conflict_resolution':False,'resource_clipping_or_state_repair':False},
 'models':models,
 'permutation_equivariance':perm,
 'audit_protocol':{'audits':{'A':3650000,'B':3750000},'episodes_per_schedule':3,'steps_per_episode':90,
                   'static_cases_per_scenario':8,'static_scenarios':6,
                   'change_density_ranges':{'standard':[1.0,1.0],'scrambled_ood':[0.963,0.9926],
                                            'blockmix':[0.6074,0.6556],'alternate':[0.9963,0.9963]}},
 'regression':{'early_v2_v4':526,'v5_excluding_v57_passed':436,'v5_excluding_v57_xfailed':1,
               'v57':118,'v6_and_system':112,'v75_v79_and_v710_v715':157,'v70_v74':57,
               'total_passed':1406,'expected_xfail':1,
               'monolithic_run':'timed out at 79%; not counted; all groups were run separately to completion'},
 'initial_signed_difference_attempt':'Archived under results_v715/pre_equivariance_fix; excluded from final model comparison.'
}
pathlib.Path('TWM_V715_Results.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
print('wrote TWM_V715_Results.json')
