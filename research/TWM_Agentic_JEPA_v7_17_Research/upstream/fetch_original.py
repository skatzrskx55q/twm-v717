"""Package the bundled upstream code, or optionally fetch a fresh Git checkout.

This package contains source code supplied by the user after Colab. Do not
misrepresent it as a live-verified upstream revision. No automatic overwrites.
Run: python upstream/fetch_original.py
Optional live refresh: python upstream/fetch_original.py --refresh
"""
from pathlib import Path
import argparse,hashlib,json,subprocess,zipfile,shutil

REPO='https://github.com/franfj/agentic-jepa.git'


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--refresh',action='store_true',help='Clone fresh into separate folder (requires internet)')
    args=ap.parse_args()
    root=Path(__file__).resolve().parents[1]
    dst=root/'original_agentic_jepa'
    if args.refresh:
        dst=root/'original_agentic_jepa_fresh'
        if dst.exists():
            raise RuntimeError('Refusing to overwrite original_agentic_jepa_fresh')
        subprocess.run(['git','clone','--depth=1',REPO,str(dst)],check=True)
        revision=subprocess.check_output(['git','-C',str(dst),'rev-parse','HEAD'],text=True).strip()
    else:
        if not (dst/'src'/'model.py').is_file():
            raise RuntimeError('No bundled source. Try --refresh with internet access.')
        meta_path=root/'upstream'/'upstream_revision.json'
        old=json.loads(meta_path.read_text()) if meta_path.exists() else {}
        revision=old.get('commit','unknown (not a Git checkout)')
    out=root/('agentic_jepa_fresh_source.zip' if args.refresh else 'agentic_jepa_original_full_source.zip')
    with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(dst.rglob('*')):
            if p.is_file() and '.git' not in p.parts and '__pycache__' not in p.parts:
                z.write(p,Path('official_agentic_jepa')/p.relative_to(dst))
    digest=hashlib.sha256(out.read_bytes()).hexdigest()
    if args.refresh:
        (root/'upstream'/'refreshed_revision.json').write_text(json.dumps(
            {'repo':REPO,'revision':revision,'sha256_archive':digest},indent=2))
    print(json.dumps({'repo':REPO,'reported_revision':revision,
        'archive':str(out),'sha256':digest,
        'source':'new Git checkout' if args.refresh else 'user-supplied bundled snapshot'},indent=2))

if __name__=='__main__':main()
