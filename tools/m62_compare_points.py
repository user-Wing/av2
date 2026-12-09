"""Compare frozen candidate points to baseline at measured quality targets."""
import argparse
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parent if HERE.name == 'tools' else HERE.parents[1]
sys.path.insert(0, str(REPO / 'tools'))
import m61_screen as m


def read_point(path):
    data = json.loads((path / 'result.json').read_text(encoding='utf-8'))
    assert data['status'] == 'PASS_FIXED_DECODE_SCORED'
    assert m.sha(path / 'stream.obu') == data['stream_sha256']
    return {'id': data['job']['id'], 'bytes': data['bytes'], 'v1': data['v1'], 'neg': data['neg'],
            'stream_sha256': data['stream_sha256'], 'decoded_sha256': data['decoded_sha256']}


def linear(points, metric, target):
    points = sorted(points, key=lambda p: p[metric])
    for a, b in zip(points, points[1:]):
        if a[metric] <= target <= b[metric] and a[metric] != b[metric]:
            t = (target - a[metric]) / (b[metric] - a[metric])
            return {'bytes': math.exp(math.log(a['bytes']) + t * (math.log(b['bytes']) - math.log(a['bytes']))),
                    'other_score': (b['neg' if metric == 'v1' else 'v1'] * t +
                                    a['neg' if metric == 'v1' else 'v1'] * (1 - t)),
                    'anchors': [a['id'], b['id']]}
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, nargs='+', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    candidate = read_point(args.candidate)
    baseline = [read_point(path) for path in args.baseline]
    result = {'candidate': candidate, 'baseline': baseline,
              'method': 'Local piecewise-linear interpolation of log bytes; no full-band acceptance.',
              'targets': {}}
    for metric in ['v1', 'neg']:
        anchor = linear(baseline, metric, candidate[metric])
        if anchor:
            result['targets'][metric] = {**anchor, 'candidate_bytes': candidate['bytes'],
                                         'ratio': candidate['bytes'] / anchor['bytes']}
    m.save(args.out, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
