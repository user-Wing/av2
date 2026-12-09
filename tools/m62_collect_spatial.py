"""Collect independently verifiable M6.2 pilot metrics and AOM ratios."""
import argparse
import json
import math
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'tools'))
import m61_screen as m


def load_evidence():
    evidence = json.loads((REPO / 'tests/r13/publish/publication/numerical-evidence.json').read_text(encoding='utf-8'))
    return evidence


def inspect_json(value):
    if isinstance(value, dict):
        print(list(value)[:40])
    elif isinstance(value, list):
        print('list', len(value), type(value[0]), value[0] if len(str(value[0])) < 500 else list(value[0]))


def interpolate(points, quality):
    # The diagnostic comparison uses local linear interpolation only. Formal
    # acceptance separately checks complete curves with PCHIP and no extrapolation.
    points = sorted(points, key=lambda p: p['v1'])
    for left, right in zip(points, points[1:]):
        if left['v1'] <= quality <= right['v1']:
            t = (quality - left['v1']) / (right['v1'] - left['v1'])
            return math.exp(math.log(left['bytes']) + t * (math.log(right['bytes']) - math.log(left['bytes'])))
    return None


def find_points(value):
    rows = []
    def walk(node, ancestry):
        if isinstance(node, dict):
            if {'bytes', 'v1', 'q'} <= node.keys() and isinstance(node['v1'], (float, int)):
                rows.append((ancestry, node))
            for key, child in node.items():
                walk(child, ancestry + [str(key)])
        elif isinstance(node, list):
            for index, child in enumerate(node):
                walk(child, ancestry + [str(index)])
    walk(value, [])
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--inspect', action='store_true')
    parser.add_argument('--campaign', type=Path, default=REPO / 'artifacts/m62-avm-rd-20261115')
    args = parser.parse_args()
    evidence = load_evidence()
    if args.inspect:
        inspect_json(evidence)
        for ancestry, point in find_points(evidence)[:60]:
            print('/'.join(ancestry), {k: point[k] for k in ['q', 'bytes', 'v1']})
        return
    groups = {'1080p': [], '2160p': []}
    for ancestry, point in find_points(evidence):
        path = '/'.join(ancestry).lower()
        if 'aom' not in path:
            continue
        resolution = ('1080p' if ancestry[:2] == ['groups', 'animation-1080-a'] else
                      '2160p' if ancestry[:2] == ['groups', 'animation-2160-a'] else None)
        if resolution and ancestry[2] == 'aom_points':
            groups[resolution].append(point)
    results = []
    for path in sorted(args.campaign.glob('points/*/result.json')):
        point = json.loads(path.read_text(encoding='utf-8'))
        if point['status'] != 'PASS_FIXED_DECODE_SCORED':
            continue
        assert m.sha(path.parent / 'stream.obu') == point['stream_sha256']
        resolution = point['job']['source']['group'].split('-')[0]
        refs = groups[resolution]
        ratio = None
        ref = None
        for candidate in sorted(refs, key=lambda p: abs(p['v1'] - point['v1'])):
            size = interpolate(refs, point['v1'])
            if size is not None:
                ratio = point['bytes'] / size
                ref = size
                break
        results.append({'id': point['job']['id'], 'bytes': point['bytes'], 'v1': point['v1'],
                        'neg': point['neg'], 'local_aom_bytes_linear': ref,
                        'local_aom_ratio_linear': ratio, 'scope': 'LOCAL_PILOT_NOT_BAND_ACCEPTANCE',
                        'stream_sha256': point['stream_sha256'], 'decoded_sha256': point['decoded_sha256']})
    m.save(args.campaign / 'analysis.json', {'points': results, 'aom_reference_points': groups,
           'method': 'Linear log-byte interpolation to the measured V1 only; not full-band or dual-metric acceptance.'})
    for result in results:
        print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
