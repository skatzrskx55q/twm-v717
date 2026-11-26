"""Package reproducible v4.13 release, with SHA256 digests of payload files.

Usage: python scripts/build_v413_release.py
"""
from pathlib import Path
import hashlib,json,zipfile
ROOT=Path(__file__).resolve().parents[1]
OUTPUT=ROOT.parent/(ROOT.name+'_Release.zip')
EXCLUDE={'RELEASE_MANIFEST.json','SHA256SUMS.txt'}

def files():
    for p in sorted(ROOT.rglob('*')):
        if not p.is_file():continue
        rel=p.relative_to(ROOT).as_posix()
        if rel in EXCLUDE:continue
        if any(part in ('__pycache__','.pytest_cache','.mypy_cache') for part in p.relative_to(ROOT).parts):continue
        if p.suffix in ('.pyc','.pyo'):continue
        if rel.startswith('experiments/v413/debug'):continue
        yield p,rel

def build():
    checks={rel:hashlib.sha256(p.read_bytes()).hexdigest() for p,rel in files()}
    metadata={
        'release':'TWM v4.13 experimental causal-program induction',
        'date':'2026-10-23',
        'status':'experimental; do not replace v4.12 in high-stakes settings',
        'full_regression_tests_passed':537,
        'new_tests':22,
        'neural_train_steps':440,
        'neural_top1_accuracy_independent':0.4015,
        'neural_top5_accuracy_independent':0.82075,
        'program_grammar_unique_boolean_functions':62,
        'independent_worlds_in_core_benchmark':512,
        'core_known_grammar_worlds':320,
        'program_active_exact_known_grammar':197,
        'prior_v412_exact_known_grammar':59,
        'exact_symbolic_program_same_algorithm':197,
        'hidden_only_unidentifiable_worlds':64,
        'unsafe_hidden_only_predictions':40,
        'limitations':[
          'all program hypotheses come from a preset Boolean grammar',
          'the neural recognizer is auxiliary; program posterior/planner are symbolic',
          'three Boolean conditions, 2-4 addressable links',
          'unsafe false extrapolations on untestable out-of-grammar laws',
          'no general causal program invention or end-to-end JEPA training'
        ],
        'file_sha256':checks,
    }
    (ROOT/'RELEASE_MANIFEST.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    checks['RELEASE_MANIFEST.json']=hashlib.sha256((ROOT/'RELEASE_MANIFEST.json').read_bytes()).hexdigest()
    (ROOT/'SHA256SUMS.txt').write_text(''.join(f'{value}  {key}\n' for key,value in sorted(checks.items())),encoding='utf8')
    with zipfile.ZipFile(OUTPUT,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for _,rel in files():z.write(ROOT/rel,arcname=f'{ROOT.name}/{rel}')
        for rel in ('RELEASE_MANIFEST.json','SHA256SUMS.txt'):
            z.write(ROOT/rel,arcname=f'{ROOT.name}/{rel}')
    with zipfile.ZipFile(OUTPUT) as z:
        assert z.testzip() is None
    print('created',OUTPUT,'bytes',OUTPUT.stat().st_size,'checksummed_files',len(checks),'archive_entries',len(checks)+1)

if __name__=='__main__':build()
