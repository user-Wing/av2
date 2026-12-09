#!/usr/bin/env python3
"""Compare the same-KEY CfL + P DCT64 stack against the CfL KEY reference."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from m63_inter_ab import load_point
from m64_inter_breakdown import frame_sizes
from m80_still_compare import frontier, interp


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference', required=True, type=Path)
    p.add_argument('--candidate', required=True, type=Path, nargs='+')
    p.add_argument('--out', required=True, type=Path)
    a = p.parse_args()
    keys, identity, points = set(), set(), []
    for i, path in enumerate([a.reference, *a.candidate]):
        row = json.loads(path.read_text(encoding='utf-8'))
        if (row['status'] != 'PASS_FIXED_DECODE_DIAGNOSTIC' or row['experiment'] != 'cfl' or
                row['cfl_stack_dct64_p'] is not bool(i)):
            raise ValueError(f'wrong scope in {path}')
        item = row['points']['key']
        point_path = path.parent / 'key/result.json'
        point, cmd = load_point(point_path)
        if (point['threads'] != 1 or point['stream_sha256'] != item['stream_sha256'] or
                point['input_sha256'] != row['prefix_sha256'] or
                point['tools']['encoder']['sha256'] != row['encoder_sha256'] or point['q'] != row['q']):
            raise ValueError(f'run metadata mismatch in {path}')
        stream = point_path.with_name('stream.obu').read_bytes()
        wire = frame_sizes(stream, (row['width'], row['height'], 10), expected_cfl=True)
        offset = wire[1]['offset']
        if len(wire) != row['frames'] or offset != item['key_bytes'] or len(stream)-offset != item['p_bytes']:
            raise ValueError(f'wrong frame byte accounting in {path}')
        keys.add(stream[:offset])
        for flag in ('--input', '--output', '--qp', '--anchor-qp'):
            cmd[cmd.index(flag)+1] = '<controlled>'
        identity.add((row['prefix_sha256'], row['encoder_sha256'], tuple(cmd),
                      tuple(point['models'][m]['sha256'] for m in ('v1','neg'))))
        points.append(dict(q=row['q'], anchor_q=row['anchor_q'], bytes=item['p_bytes'],
                           v1=item['p_v1'], neg=item['p_neg'], stream_sha256=item['stream_sha256']))
    if len(keys) != 1 or len(identity) != 1:
        raise ValueError('not the same frozen source, command profile, and complete KEY prefix')
    base, candidates = points[0], points[1:]
    for item in candidates:
        item.update(p_byte_delta=item['bytes']-base['bytes'], p_v1_delta=item['v1']-base['v1'],
                    p_neg_delta=item['neg']-base['neg'])
    result = dict(status='DIAGNOSTIC_SAME_KEY_LOCAL_NO_EXTRAPOLATION', key_obu_exact=True,
                  key_obu_sha256=hashlib.sha256(next(iter(keys))).hexdigest(), reference=base,
                  candidates=candidates, matched={})
    for metric, other in [('v1', 'neg'), ('neg', 'v1')]:
        match = interp(frontier(candidates, metric), metric, base[metric])
        if match:
            rate = math.exp(match[0])
            result['matched'][metric] = dict(target=base[metric], p_bytes=rate, ratio=rate/base['bytes'],
                                             other_score_delta=match[1]-base[other])
    with a.out.open('x', encoding='utf-8') as f:
        json.dump(result, f, indent=2)
        f.write('\n')


if __name__ == '__main__':
    main()
