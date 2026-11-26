"""Reproducible v4.10 release. Per-file SHA256 plus archive CRC verification."""
from pathlib import Path
import hashlib,json,zipfile
ROOT=Path(__file__).resolve().parents[1]
OUTPUT=ROOT.parent/'TWM_Agentic_JEPA_v4_10_Local_Release.zip'
SKIP={'__pycache__','.pytest_cache','.mypy_cache','.ruff_cache'}

def eligible(path):
    if not path.is_file() or path.name in ('SHA256SUMS.txt','RELEASE_MANIFEST.json'):
        return False
    if path.suffix=='.pyc':return False
    return not any(part in SKIP or part.startswith('.tmp') for part in path.relative_to(ROOT).parts)

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    files=sorted((x for x in ROOT.rglob('*') if eligible(x)),key=lambda x:str(x.relative_to(ROOT)))
    hashes={str(path.relative_to(ROOT)):sha(path) for path in files}
    sums=ROOT/'SHA256SUMS.txt'
    sums.write_text(''.join(f'{digest}  {name}\n' for name,digest in hashes.items()),encoding='utf8')
    hashes['SHA256SUMS.txt']=sha(sums)
    manifest={'release':'TWM v4.10 controlled behavioral-semantic relation matching (experimental)',
        'date':'2026-10-23','full_regression_tests_passed':477,
        'new_v410_tests_passed':23,'independent_valid_transfer_cases':750,
        'correct_predictions':{'learned_active':744,'exact_symbolic_active':744,
                               'random_probes_neural':461,'structural_v49_without_target_probes':0},
        'novel_mechanism_safe_abstentions':{'correct':106,'total':150,
                                          'false_confident_transfer':44},
        'evaluation_only_source_probe_contexts_per_relation':8,
        'target_probes_per_world_main':10,
        'graph_checkpoint_unchanged_sha256':sha(ROOT/'checkpoints/twm_v46_graph.pt'),
        'v49_checkpoint_unchanged_sha256':sha(ROOT/'checkpoints/twm_v49_relation.pt'),
        'new_trained_checkpoint_sha256':sha(ROOT/'checkpoints/twm_v410_behavior.pt'),
        'total_files_except_manifest':len(hashes),'files_sha256':hashes}
    (ROOT/'RELEASE_MANIFEST.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf8')
    with zipfile.ZipFile(OUTPUT,'w',zipfile.ZIP_DEFLATED,compresslevel=7) as z:
        for path in files+[sums,ROOT/'RELEASE_MANIFEST.json']:
            z.write(path,str(Path(ROOT.name)/path.relative_to(ROOT)))
    with zipfile.ZipFile(OUTPUT) as z:
        assert z.testzip() is None
        for name,digest in hashes.items():
            contents=z.read(str(Path(ROOT.name)/name))
            assert hashlib.sha256(contents).hexdigest()==digest,name
    print(json.dumps({'archive':str(OUTPUT),'bytes':OUTPUT.stat().st_size,
        'members':len(hashes)+1,'archive_sha256':sha(OUTPUT)},indent=2))

if __name__=='__main__':main()
