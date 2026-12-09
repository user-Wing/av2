"""Compare candidate points against the frozen baseline curve at their own quality.

Baseline curve = published previous_best points (same source frame, same models,
same stream identity at Q100 as the frozen baseline build) plus any newly
measured fill points. Candidate points are compared at their own measured
V1 (primary) and NEG, using local piecewise-linear interpolation of log bytes.
No extrapolation: a target outside the measured baseline range is reported as
incomparable rather than interpolated.
"""
import argparse
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parent if HERE.name == 'tools' else HERE.parents[1]
sys.path.insert(0, str(REPO / 'tools'))
sys.path.insert(0, str(REPO / 'artifacts/m62-2d-size-20261106/python-deps'))
import m61_screen as m

EVIDENCE = REPO / 'tests/r13/publish/publication/numerical-evidence.json'


def read_point(path):
    data = json.loads((path / 'result.json').read_text(encoding='utf-8'))
    assert data['status'] == 'PASS_FIXED_DECODE_SCORED', path
    assert m.sha(path / 'stream.obu') == data['stream_sha256'], path
    job = data['job']
    return {'id': job['id'], 'q': job.get('q', job.get('qp')), 'bytes': data['bytes'],
            'v1': data['v1'], 'neg': data['neg'],
            'stream_sha256': data['stream_sha256'], 'decoded_sha256': data['decoded_sha256']}


def baseline_curve(group, fills):
    evidence = json.loads(EVIDENCE.read_text(encoding='utf-8'))
    record = evidence['groups'][group]
    points = [{'id': f'baseline-q{p["q"]}', 'q': p['q'], 'bytes': p['bytes'],
               'v1': p['v1'], 'neg': p['neg']} for p in record['previous_best'][0]['points']]
    known = {p['q'] for p in points}
    for path in fills:
        point = read_point(path)
        if point['q'] in known:
            same = next(p for p in points if p['q'] == point['q'])
            assert same['bytes'] == point['bytes'], f'q{point["q"]} fill disagrees with published point'
            continue
        points.append(point)
    points.sort(key=lambda p: p['q'], reverse=True)
    return points


def interpolate(points, metric, target):
    """Least bytes on the measured baseline curve reaching >= target on metric."""
    ordered = sorted(points, key=lambda p: p[metric])
    for a, b in zip(ordered, ordered[1:]):
        if a[metric] <= target <= b[metric]:
            span = b[metric] - a[metric]
            t = 0.0 if span == 0 else (target - a[metric]) / span
            size = math.exp(math.log(a['bytes']) + t * (math.log(b['bytes']) - math.log(a['bytes'])))
            other = 'neg' if metric == 'v1' else 'v1'
            return {'baseline_bytes': size,
                    'baseline_other_score': a[other] + t * (b[other] - a[other]),
                    'anchors': [a['id'], b['id']]}
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--group', required=True)
    parser.add_argument('--candidate', type=Path, nargs='+', required=True)
    parser.add_argument('--fill', type=Path, nargs='*', default=[])
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    curve = baseline_curve(args.group, args.fill)
    rows = []
    for path in args.candidate:
        point = read_point(path)
        row = {'candidate': point, 'comparisons': {}}
        for metric in ('v1', 'neg'):
            anchor = interpolate(curve, metric, point[metric])
            if anchor is None:
                row['comparisons'][metric] = {'status': 'OUTSIDE_MEASURED_BASELINE_RANGE'}
            else:
                row['comparisons'][metric] = {
                    'status': 'LOCAL_INTERPOLATED',
                    **anchor,
                    'ratio': point['bytes'] / anchor['baseline_bytes'],
                    'candidate_other_score': point['neg' if metric == 'v1' else 'v1'],
                    'other_score_delta': (point['neg' if metric == 'v1' else 'v1'] -
                                          anchor['baseline_other_score']),
                }
        rows.append(row)
    result = {'group': args.group, 'baseline_points': len(curve), 'baseline_curve': curve,
              'candidates': rows,
              'method': 'Locally interpolated log-byte comparison at the candidate measured quality. '
                        'Not a full 93-97 band acceptance and no extrapolation.'}
    m.save(args.out, result)
    for row in rows:
        print(row['candidate']['id'], row['candidate']['bytes'], row['candidate']['v1'],
              row['candidate']['neg'])
        for metric, value in row['comparisons'].items():
            if value['status'] == 'LOCAL_INTERPOLATED':
                print(f"  same-{metric}: {value['ratio']:.6f}x  "
                      f"baseline={value['baseline_bytes']:.1f}B  "
                      f"other-delta={value['other_score_delta']:+.4f}")
            else:
                print(f'  same-{metric}: {value["status"]}')


if __name__ == '__main__':
    main()