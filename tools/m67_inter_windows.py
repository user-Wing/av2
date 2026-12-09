"""Diagnose temporal quality drift in completed native inter streams."""
import argparse
import json
from pathlib import Path
from statistics import fmean

from m67_inter_curve import PASS, file_sha


def load(path):
    row = json.loads(path.read_text(encoding='utf-8'))
    if row['status'] != PASS:
        raise ValueError(f'point is not a completed native stream: {path}')
    directory = path.parent
    stream = directory / 'stream.obu'
    if stream.stat().st_size != row['bytes'] or file_sha(stream) != row['stream_sha256']:
        raise ValueError(f'compressed stream mismatch: {path}')
    frames = json.loads((directory / 'metrics.json').read_text(encoding='utf-8'))['frames']
    if [r['frameNum'] for r in frames] != list(range(row['frames'])):
        raise ValueError(f'incomplete scores: {path}')
    for metric in ('v1', 'neg'):
        if abs(fmean(r['metrics'][metric] for r in frames) - row[metric]) > 1e-6:
            raise ValueError(f'per-frame {metric} differs from declared mean: {path}')
    sizes = None
    breakdown = directory / 'breakdown.json'
    if breakdown.exists():
        data = json.loads(breakdown.read_text(encoding='utf-8'))
        sizes = [f['bytes'] for f in data['frames']]
        if data['stream_sha256'] != row['stream_sha256'] or len(sizes) != len(frames) or sum(sizes) != row['bytes']:
            raise ValueError(f'OBU allocation does not match stream: {path}')
    return row, frames, sizes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--points', nargs='+', type=Path, required=True)
    p.add_argument('--window', type=int, default=48)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.window < 1:
        p.error('window must be positive')
    data = [load(path) for path in a.points]
    first, _, _ = data[0]
    for row, _, _ in data[1:]:
        if (row['source'], row['models'], row['tools']['vmaf']['sha256']) != (
                first['source'], first['models'], first['tools']['vmaf']['sha256']):
            raise ValueError('window comparison requires identical input, display order and models')
    windows = []
    for start in range(0, first['frames'], a.window):
        end = min(start+a.window, first['frames'])
        points = []
        for row, frames, sizes in data:
            v1 = [r['metrics']['v1'] for r in frames[start:end]]
            neg = [r['metrics']['neg'] for r in frames[start:end]]
            points.append({'bytes': sum(sizes[start:end]) if sizes is not None else None,
                           'v1': fmean(v1), 'neg': fmean(neg), 'min_v1': min(v1),
                           'min_v1_frame': start + v1.index(min(v1)), 'min_neg': min(neg),
                           'num_below_v1_93': sum(s < 93 for s in v1)})
        windows.append({'start_inclusive': start, 'end_exclusive': end, 'points': points})
    report = {'status': 'DIAGNOSTIC_FULL_STREAM_WINDOWS_NOT_RD_CURVE', 'input_sha256': first['input_sha256'],
              'frames': first['frames'], 'manifests': [str(path.resolve()) for path in a.points],
              'windows': windows,
              'note': 'Scores come from complete streams; windows are not independently encoded sections. Whole streams only for formal bitrate/quality.'}
    with a.out.open('x', encoding='utf-8') as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write('\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
