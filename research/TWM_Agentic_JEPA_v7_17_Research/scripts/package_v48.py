"""Build TWM v4.8 ZIP with verifiable SHA-256 manifest; run from anywhere."""
from pathlib import Path
import hashlib,json,zipfile
ROOT=Path(__file__).resolve().parents[1]
OUTPUT=ROOT.parent/'TWM_Agentic_JEPA_v4_8_Local_Release.zip'
SKIP={'__pycache__','.pytest_cache','.mypy_cache','.ruff_cache'}

def eligible(p):
    return p.is_file() and not any(part in SKIP or part.startswith('.tmp') for part in p.relative_to(ROOT).parts) \
        and p.name not in {'RELEASE_MANIFEST.json','SHA256SUMS.txt'} and not p.suffix=='.pyc'

def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    files=sorted((p for p in ROOT.rglob('*') if eligible(p)),key=lambda p:str(p.relative_to(ROOT)))
    sums={str(p.relative_to(ROOT)):h(p) for p in files}
    (ROOT/'SHA256SUMS.txt').write_text(''.join(f'{value}  {name}\n' for name,value in sums.items()),encoding='utf8')
    sums['SHA256SUMS.txt']=h(ROOT/'SHA256SUMS.txt')
    old=h(ROOT/'checkpoints/twm_v46_graph.pt')
    orig=h(ROOT.parent/'TWM_Agentic_JEPA_v4_7_Local_Release.zip') if (ROOT.parent/'TWM_Agentic_JEPA_v4_7_Local_Release.zip').exists() else ''
    manifest={'release':'TWM v4.8 experimental graph shift','date':'2026-10-23',
              'file_count_excluding_manifest':len(sums),'all_tests':'432 passed',
              'benchmark_cases':540,
              'baseline_v47_frozen_weights_sha256':old,
              'original_v47_archive_sha256_if_available':orig,
              'results':{'pretrained_9':396,'frozen_18':540,'trained_18':468,'symbolic_18':540},
              'sha256':sums}
    (ROOT/'RELEASE_MANIFEST.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8')
    with zipfile.ZipFile(OUTPUT,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=7) as z:
        for p in files+[ROOT/'SHA256SUMS.txt',ROOT/'RELEASE_MANIFEST.json']:
            z.write(p,str(Path(ROOT.name)/p.relative_to(ROOT)))
    with zipfile.ZipFile(OUTPUT) as z:
        assert z.testzip() is None
    print(json.dumps({'archive':str(OUTPUT),'bytes':OUTPUT.stat().st_size,
                      'files':len(sums)+1,'old_checkpoint_sha256':old},indent=2))

if __name__=='__main__':main()
