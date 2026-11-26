"""Explain verified structural migration via AST; never silently map incompatible weights."""
from pathlib import Path
import ast

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = ROOT / 'original_agentic_jepa' / 'src' / 'model.py'
MODERN = ROOT / 'twm' / 'model.py'


def classes(filename):
    tree = ast.parse(filename.read_text(encoding='utf-8'))
    return [n.name for n in tree.body if isinstance(n, ast.ClassDef)]


def main():
    if ORIGINAL.exists():
        print('OFFICIAL classes:', ', '.join(classes(ORIGINAL)))
    else:
        print('Original unavailable; in Colab run upstream/fetch_original.py')
    print('TWM prototype classes:', ', '.join(classes(MODERN)))
    print('Changes: LLM text state/action encoders → typed-atom set encoder;')
    print('         one global latent prediction → validity + per-fact sparse edits + latent JEPA;')
    print('         text-goal selection → autonomous structured state rollouts;')
    print('         LLM weights NOT transplanted (incompatible representation).')


if __name__ == '__main__':
    main()
