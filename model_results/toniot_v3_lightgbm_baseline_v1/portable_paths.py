from pathlib import Path, PureWindowsPath
import hashlib

LEGACY_ROOT=PureWindowsPath('D:/FYP-AdversarialAttacks')

def input_path(root, recorded):
    """Rebase only known manifest paths; never fall back to the original drive."""
    old=PureWindowsPath(recorded)
    try:rel=old.relative_to(LEGACY_ROOT)
    except ValueError:raise ValueError(f'Unexpected manifest root: {recorded}')
    if '..' in rel.parts:raise ValueError('Parent traversal in manifest')
    root=Path(root).resolve();p=root.joinpath(*rel.parts).resolve()
    if not p.is_relative_to(root):raise ValueError('Input escapes project root')
    return p

def verify_input(root,recorded,expected):
    p=input_path(root,recorded)
    if p.stat().st_size!=expected['bytes']:raise RuntimeError(f'Input size mismatch: {p}')
    digest=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):digest.update(block)
    if digest.hexdigest()!=expected['sha256']:raise RuntimeError(f'Input hash mismatch: {p}')
    return p

if __name__=='__main__':
    import json
    folder=Path(__file__).resolve().parent
    cfg=json.loads((folder/'configuration.json').read_text(encoding='utf-8-sig'))
    for name,expected in cfg['inputs'].items():
        p=verify_input(folder.parents[1],name,expected)
        print('Verified:',p,flush=True)
    print('All manifest input sizes and SHA-256 hashes verified. No training performed.')
