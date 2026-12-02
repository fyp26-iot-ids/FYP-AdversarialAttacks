"""Run LightGBM and PGD with the existing prepared splits."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from Model.pipeline import run as train_model
from Model.preprocessor_artifact import preprocessing_artifact
from Model.baseline import verified_baseline
from pre_processing.preprocess_shared import PROJECT_ROOT, run_pipeline as run_preprocessing


def available_memory_bytes():
    if sys.platform != 'win32':
        return None
    import ctypes
    class MemoryStatus(ctypes.Structure):
        _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong),
                    ('total_phys', ctypes.c_ulonglong), ('available_phys', ctypes.c_ulonglong),
                    ('total_page', ctypes.c_ulonglong), ('available_page', ctypes.c_ulonglong),
                    ('total_virtual', ctypes.c_ulonglong), ('available_virtual', ctypes.c_ulonglong),
                    ('available_extended', ctypes.c_ulonglong)]
    status = MemoryStatus()
    status.length = ctypes.sizeof(status)
    return status.available_phys if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)) else None


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sample-size',type=int,default=100000,help='Number of held-out LightGBM true-positive attack flows (default: 100000).')
    parser.add_argument('--epsilon',type=float,default=.5,help='PGD budget in prepared feature units (default: 0.5).')
    parser.add_argument('--reuse-model',action='store_true',help='Use the saved LightGBM model and its verified test baseline instead of retraining.')
    args=parser.parse_args()
    if args.sample_size<1 or not 0<args.epsilon<=1: parser.error('sample-size must be positive and epsilon must be in (0, 1]')
    dataset='Raw_DATASET'
    prepared = PROJECT_ROOT/'data_split'/dataset
    # run_preprocessing(PROJECT_ROOT / dataset, prepared)  # Reuse existing splits.
    try:
        artifact = preprocessing_artifact()
        print(f'Using preprocessing settings: {artifact}', flush=True)
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    for split in ('train', 'validation', 'test'):
        if not list((prepared / split).glob('*.csv')):
            raise SystemExit(f'No prepared CSV files found in {prepared / split}.')
    available = available_memory_bytes()
    min_gib = 1.5 if args.reuse_model else 2.0
    if available is not None and available < min_gib * 1024**3:
        raise SystemExit(f'Not starting: only {available / 1024**3:.2f} GiB RAM is available. Free at least {min_gib:g} GiB; more may be needed.')
    if args.reuse_model:
        _, report = verified_baseline()
        print(f'Using saved LightGBM model and verified baseline: {report}', flush=True)
    else:
        train_model([dataset])
    env=os.environ.copy(); env['PGD_SAMPLE_SIZE']=str(args.sample_size)
    for name,extra in [('export_preprocessor.py',[]),('build_constraints.py',[]),('train_surrogate.py',[]),('select_test_candidates_100k.py',[]),('attack_pgd_test_100k.py',[str(args.epsilon)]),('evaluate_lightgbm.py',[str(args.epsilon)])]:
        print(f'\n--- {name} ---',flush=True)
        subprocess.run([sys.executable,'-u',str(PROJECT_ROOT/'scripts'/name),*extra],cwd=PROJECT_ROOT,env=env,check=True)

if __name__=='__main__': main()
