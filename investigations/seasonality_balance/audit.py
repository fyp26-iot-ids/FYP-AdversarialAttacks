"""Read-only, chunked timestamp/class audit. No fitting or resampling."""
import argparse
from collections import Counter
from pathlib import Path
import json
import time
import pandas as pd
import numpy as np


def audit(data_dir, output, chunksize=100000):
    started = time.perf_counter()
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite {output}')
    paths = [data_dir / f'Network_dataset_{i}.csv' for i in range(1, 23)]
    paths.append(data_dir / 'Network_dataset_23(in).csv')
    files, hours, days = [], Counter(), Counter()
    expected = None
    max_chunk = 0
    for path in paths:
        before = path.stat()
        header = pd.read_csv(path, nrows=0).columns.tolist()
        if expected is None:
            expected = header
        if not {'ts', 'label', 'type'}.issubset(header):
            raise ValueError(f'Missing required audit columns: {path.name}')
        classes, types = Counter(), Counter()
        rows = invalid = reversals = 0
        lo = hi = previous = None
        for frame in pd.read_csv(path, usecols=['ts', 'label', 'type'], dtype='string', chunksize=chunksize):
            max_chunk = max(max_chunk, int(frame.memory_usage(deep=True).sum()))
            rows += len(frame)
            labels = frame.label.str.strip().fillna('<missing>')
            classes.update(labels.tolist())
            types.update(frame['type'].str.strip().fillna('<missing>').tolist())
            numeric = pd.to_numeric(frame.ts.str.strip(), errors='coerce')
            dates = pd.to_datetime(numeric, unit='s', utc=True, errors='coerce')
            invalid += int(dates.isna().sum())
            valid = dates.notna()
            values = numeric[valid].to_numpy(dtype='float64')
            if len(values):
                reversals += int(np.sum(np.diff(values) < 0))
                if previous is not None:
                    reversals += int(values[0] < previous)
                previous = float(values[-1])
                lo = min(lo, float(values.min())) if lo is not None else float(values.min())
                hi = max(hi, float(values.max())) if hi is not None else float(values.max())
            grouped = pd.DataFrame({'hour': dates[valid].dt.floor('h').astype(str), 'label': labels[valid]})
            hours.update({tuple(k): int(v) for k, v in grouped.value_counts().items()})
            grouped['day'] = grouped.hour.str[:10]
            days.update({tuple(k): int(v) for k, v in grouped[['day', 'label']].value_counts().items()})
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise RuntimeError(f'Source changed during audit: {path}')
        files.append(dict(file=path.name, rows=rows, columns=header, header_matches_first=(header == expected), classes=dict(classes), attack_types=dict(types),
                          timestamp_min=lo, timestamp_max=hi, invalid_timestamps=invalid,
                          backwards_timestamp_steps=reversals))
        print(f'{path.name}: {rows:,} rows; labels={dict(classes)}', flush=True)
    totals = Counter()
    for f in files:
        totals.update(f['classes'])
    hourly = [dict(hour=h, label=l, count=n) for (h,l),n in sorted(hours.items())]
    daily = [dict(day=d, label=l, count=n) for (d,l),n in sorted(days.items())]
    report = dict(files=files, total_rows=sum(f['rows'] for f in files), classes=dict(totals),
                  header=expected, hourly_counts_utc=hourly, daily_counts_utc=daily,
                  runtime_seconds=time.perf_counter()-started, max_chunk_dataframe_bytes=max_chunk,
                  chunksize=chunksize, sampling='None; all rows scanned',
                  limitations=['Unix seconds interpretation; original capture timezone unverified.',
                    'Counts measure recorded flows, not bytes or a verified continuous capture.',
                    'Empty time bins do not distinguish missing capture from zero traffic.',
                    'Timestamp patterns alone cannot establish seasonality or justify deseasonalization.',
                    'Dataframe memory is not total process peak RAM.',
                    'Source size and modification-time checks are not cryptographic integrity checks.'])
    output.mkdir(parents=True)
    (output/'audit.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    lines = ['# Timestamp and class-distribution audit', '',
             f"Scanned {report['total_rows']:,} rows in {len(files)} files without sampling.",
             f"Runtime: {report['runtime_seconds']:.1f} seconds. Chunk size: {chunksize:,} rows.", '',
             '| Label | Count | Percentage |', '|---|---:|---:|']
    for label,count in sorted(totals.items()):
        lines.append(f'| {label} | {count:,} | {100*count/report["total_rows"]:.3f}% |')
    lines += ['', '## Daily counts (UTC)', '', '| Date | Normal (0) | Attack (1) |', '|---|---:|---:|']
    for day in sorted({d for d,l in days}):
        lines.append(f'| {day} | {days[(day,"0")]:,} | {days[(day,"1")]:,} |')
    lines += ['', '## Interpretation and next experiment', '',
        'Daily/hourly variation is descriptive evidence, not proof of a repeated seasonal process. Do not deseasonalize yet.',
        'Preserve baseline and fixed evaluation rows. Provisionally interpret 60/40 as Attack/Normal training proportions; instructor confirmation remains needed.',
        'Random oversampling repeats Normal records; SMOTENC generates synthetic records with mixed feature types. These must be separate, named experiments.',
        'For 60% Attack / 40% Normal, target Normal count is ceil(2 * Attack / 3), not 60% of the Attack count.',
        'Resample only fold-training rows. Never resample validation/test. Explicitly compare balanced class weights versus resampling without weights.',
        'Before training, run a small RAM check and review the existing fold-level preprocessing protocol; preprocessing fitted on all training rows is not fold-local fitting.',
        'Compare balanced accuracy, both class recalls and false-alarm rate. No model has been trained by this audit.', '', '## Limitations', '']
    lines += ['- '+s for s in report['limitations']]
    (output/'audit.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(f'Saved {output}', flush=True)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--chunksize', type=int, default=100000)
    a = p.parse_args()
    audit(a.data_dir, a.output_dir, a.chunksize)
