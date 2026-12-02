"""Locate and validate preprocessing settings for the existing dataset split."""
from pathlib import Path
import hashlib
import json

ROOT=Path(__file__).resolve().parents[1]

def preprocessing_artifact():
    original=ROOT/'data_split'/'Raw_DATASET'/'preprocessor.joblib'
    if original.is_file():
        return original
    rebuilt=ROOT/'model_results'/'Raw_DATASET'/'preprocessor.joblib'
    manifest=rebuilt.with_name('preprocessor_reconstruction.json')
    if not rebuilt.is_file() or not manifest.is_file():
        raise FileNotFoundError('Missing fitted preprocessing settings and verified reconstruction. Run falsification_luqman/reconstruct_preprocessor.py first.')
    report=json.loads(manifest.read_text(encoding='utf-8'))
    if hashlib.sha256(rebuilt.read_bytes()).hexdigest()!=report.get('preprocessor_sha256'):
        raise ValueError('Reconstructed preprocessor has changed; do not use it.')
    for directory,key in [(ROOT/'Raw_DATASET','raw_training_files'),(ROOT/'data_split'/'Raw_DATASET'/'train','prepared_training_files')]:
        entries=report.get(key)
        if not isinstance(entries,list) or not entries:
            raise ValueError('Preprocessor reconstruction manifest is incomplete.')
        for item in entries:
            name=item['name']
            if Path(name).name!=name: raise ValueError('Invalid file name in preprocessing manifest.')
            path=directory/name
            st=path.stat()
            if st.st_size!=item['bytes'] or st.st_mtime_ns!=item['mtime_ns']:
                raise ValueError(f'Preprocessor reconstruction no longer matches {path}.')
    return rebuilt
