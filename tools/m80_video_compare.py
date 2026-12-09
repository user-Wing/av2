"""Estimate local P rate changes only for byte-identical KEY OBU prefixes."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from m61_screen import save
from m63_inter_ab import load_point
from m64_inter_breakdown import frame_sizes
from m80_still_compare import frontier, interp, summarize


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reports', type=Path, nargs='+', required=True)
    p.add_argument('--reference', choices=('off', 'key'), default='off')
    p.add_argument('--candidate', choices=('p', 'all'), default='p')
    p.add_argument('--reference-q', type=int, default=97, help='base P quantizer whose quality is matched')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    signatures, keys, sequences = set(), set(), set()
    data: dict[str, dict] = {args.reference: {}, args.candidate: {}}
    for path in args.reports:
        row = json.loads(path.read_text(encoding='utf-8'))
        if row['status'] != 'PASS_FIXED_DECODE_DIAGNOSTIC':
            raise ValueError(f'incomplete comparison: {path}')
        signatures.add(tuple(row[k] for k in ('encoder_sha256', 'prefix_sha256', 'experiment',
                                             'frames', 'width', 'height', 'key_q')) +
                       (row.get('ibp', False), row.get('cfl_stack_dct64_p', False)))
        for scope in data:
            if scope not in row['points']:
                continue
            point_path = path.parent / scope / 'result.json'
            point, cmd = load_point(point_path)
            item = row['points'][scope]
            if (point['stream_sha256'] != item['stream_sha256'] or point['input_sha256'] != row['prefix_sha256'] or
                point['tools']['encoder']['sha256'] != row['encoder_sha256'] or point['threads'] != 1):
                raise ValueError(f'inconsistent quality identity: {point_path}')
            geometry = row['width'], row['height'], 10
            stream = point_path.with_name('stream.obu').read_bytes()
            frames = frame_sizes(stream, geometry, expected_ibp=row.get('ibp', False),
                                qm12_scope=scope if row['experiment'] == 'qm12' else None)
            offset = frames[1]['offset']
            if len(frames) != row['frames'] or offset != item['key_bytes'] or len(stream)-offset != item['p_bytes']:
                raise ValueError(f'frame allocation mismatch: {point_path}')
            keys.add(stream[:offset])
            for flag in ('--input', '--output', '--qp', '--anchor-qp'):
                cmd[cmd.index(flag)+1] = '<controlled>'
            sequences.add((tuple(cmd), row['anchor_q']-row['q'],
                           tuple(point['models'][m]['sha256'] for m in ('v1', 'neg'))))
            q = row['q']
            if point['q'] != q:
                raise ValueError(f'inconsistent P quantizer: {point_path}')
            if q in data[scope]:
                raise ValueError(f'duplicate scope {scope} Q{q}')
            data[scope][q] = dict(q=q, bytes=item['p_bytes'], v1=item['p_v1'], neg=item['p_neg'],
                                  point=str(point_path.resolve()), stream_sha256=point['stream_sha256'])
    if len(signatures) != 1 or len(keys) != 1 or len(sequences) != 1:
        raise ValueError('different experiment, frozen command profile or KEY bytes')
    ref, cand = (sorted(data[s].values(), key=lambda x: x['q']) for s in (args.reference, args.candidate))
    base = data[args.reference][args.reference_q]
    if len(ref) < 2 or len(cand) < 2:
        raise ValueError('need at least two points per curve')
    result = dict(status='DIAGNOSTIC_SAME_KEY_LOCAL_NO_EXTRAPOLATION', key_obu_exact=True,
                  key_obu_sha256=hashlib.sha256(next(iter(keys))).hexdigest(),
                  reference=ref, candidate=cand, reference_q=args.reference_q)
    for metric, other in [('v1', 'neg'), ('neg', 'v1')]:
        ratio = summarize(cand, ref, metric, (-math.inf, math.inf))
        match = interp(frontier(cand, metric), metric, base[metric])
        if match:
            rate = math.exp(match[0])
            ratio['at_reference_q'] = dict(target=base[metric], reference_p_bytes=base['bytes'],
                                           candidate_interpolated_p_bytes=rate, ratio=rate/base['bytes'],
                                           other_score_delta=match[1]-base[other])
        result[metric] = ratio
    save(args.out, result)


if __name__ == '__main__':
    main()
