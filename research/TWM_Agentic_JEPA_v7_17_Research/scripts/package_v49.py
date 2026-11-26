"""Package v4.9, SHA manifest and CRC/byte-for-byte verification."""
from pathlib import Path
import hashlib,json,zipfile
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT.parent/'TWM_Agentic_JEPA_v4_9_Local_Release.zip'
SKIP={'__pycache__','.pytest_cache','.mypy_cache','.ruff_cache'}

def eligible(p):
    if not p.is_file() or p.name in ('SHA256SUMS.txt','RELEASE_MANIFEST.json'):return False
    if p.suffix=='.pyc':return False
    return not any(part in SKIP or part.startswith('.tmp') for part in p.relative_to(ROOT).parts)

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    files=sorted((x for x in ROOT.rglob('*') if eligible(x)),key=lambda x:str(x.relative_to(ROOT)))
    sha={str(p.relative_to(ROOT)):digest(p) for p in files}
    (ROOT/'SHA256SUMS.txt').write_text(''.join(f'{v}  {k}\n' for k,v in sha.items()),encoding='utf-8')
    sha['SHA256SUMS.txt']=digest(ROOT/'SHA256SUMS.txt')
    manifest={'release':'TWM v4.9 cross-world predicate alignment experimental',
        'date':'2026-10-23','total_files_except_manifest':len(sha),
        'total_pytests':454,'two_independent_evaluations':450,
        'scores':{'learned':419,'fixed_signature':272,'old_name_only':120,
                  'oracle_true_map_upper_ceiling_not_available_at_inference':450},
        'graph_checkpoint_v46_unchanged_sha256':digest(ROOT/'checkpoints/twm_v46_graph.pt'),
        'new_trained_checkpoint_sha256':digest(ROOT/'checkpoints/twm_v49_relation.pt'),
        'files_sha256':sha}
    (ROOT/'RELEASE_MANIFEST.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
    with zipfile.ZipFile(OUT,'w',zipfile.ZIP_DEFLATED,compresslevel=7) as z:
        for f in files+[ROOT/'SHA256SUMS.txt',ROOT/'RELEASE_MANIFEST.json']:
            z.write(f,str(Path(ROOT.name)/f.relative_to(ROOT)))
    with zipfile.ZipFile(OUT) as z:
        assert z.testzip() is None
        for name,shahex in sha.items():
            got=hashlib.sha256(z.read(str(Path(ROOT.name)/name))).hexdigest()
            assert got==shahex,name
    print(json.dumps({'archive':str(OUT),'bytes':OUT.stat().st_size,
                      'file_count':len(sha)+1,'sha256':digest(OUT)},indent=2))

if __name__=='__main__':main()
