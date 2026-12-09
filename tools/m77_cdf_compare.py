#!/usr/bin/env python3
"""Compare paired, scored CDF-off/on video runs without calling equal-Q equal quality."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from m64_inter_breakdown import frame_sizes
from m73_anchor_compare import load, verify
from m77_cdf_inherit_smoke import read_cdf_trace


def compare(off, on, bit_depth):
    a, b = (load(d/'result.json') for d in (off, on))
    assert a.get('cdf_inherit', 'off') == 'off' and b['cdf_inherit'] == 'on'
    keys = ('mode', 'frames', 'width', 'height', 'fps', 'input_sha256', 'threads', 'q', 'key_qp',
            'anchor_qp', 'motion_opt', 'entropy_adapt', 'dual_ref_period', 'dual_ref_policy',
            'dual_ref_cadence', 'inter_fine', 'inter_skip', 'inter_tail', 'preset', 'models')
    for k in keys:
        assert a.get(k) == b.get(k), k
    for tool in ('decoder', 'vmaf'):
        assert a['tools'][tool]['sha256'] == b['tools'][tool]['sha256'], tool
    metrics = [verify(d, r) for d, r in zip((off, on), (a, b), strict=True)]
    streams = [(d/'stream.obu').read_bytes() for d in (off, on)]
    dim = (a['width'], a['height'], bit_depth)
    wire = [frame_sizes(data, dim) for data in streams]
    assert all(len(w) == a['frames'] for w in wire)
    assert streams[0][:wire[0][1]['offset']] == streams[1][:wire[1][1]['offset']]
    trace = read_cdf_trace(on/'encode.log')
    assert len(trace) == b['frames']
    rows, groups, slots, changed_masks = [], defaultdict(lambda: [0, 0]), [-1, -1], 0
    for i, (x, y, ma, mb, tr) in enumerate(zip(*wire, *metrics, trace, strict=True)):
        assert ma['frameNum'] == mb['frameNum'] == tr[0] == x['display_index'] == y['display_index'] == i
        assert x['cdf_inherit'] is False and y['cdf_inherit'] == bool(i)
        for f in (x, y):
            q = a['key_qp'] if not i else a['anchor_qp'] if f['refresh_mask'] & 2 else a['q']
            assert f['base_q_idx'] == q + (48 if bit_depth == 10 else 0)
        seed = y['reference_display_indices'][0] if i else -1
        if not i or y['refresh_mask'] & 1:
            slots[0] = i
        if i and y['refresh_mask'] & 2:
            slots[1] = i
        assert tr[1:] == (seed, *slots)
        changed_masks += x['refresh_mask'] != y['refresh_mask']
        group = 'key' if not i else 'anchor' if y['refresh_mask'] & 2 else 'other_P'
        for side, f in enumerate((x, y)):
            groups[group][side] += f['bytes']
        rows.append({'frame':i, 'bytes_off':x['bytes'], 'bytes_on':y['bytes'], 'primary_display_index':seed,
                     'v1_delta':mb['metrics']['v1'] - ma['metrics']['v1'],
                     'neg_delta':mb['metrics']['neg'] - ma['metrics']['neg']})
    if a.get('dual_ref_cadence', 'fixed') == 'fixed':
        assert changed_masks == 0
    assert sum(row['bytes_off'] for row in rows) == a['bytes']
    assert sum(row['bytes_on'] for row in rows) == b['bytes']
    scores = ('bytes', 'v1', 'neg', 'stream_sha256', 'decoded_sha256')
    return {'status':'PASS_FIXED_DECODE_CDF_COMPARISON', 'scope':'Equal Q path; not a rate interpolation.',
            'off':{k:a[k] for k in scores}, 'on':{k:b[k] for k in scores},
            'bytes_ratio_on_over_off':b['bytes']/a['bytes'], 'v1_delta':b['v1']-a['v1'],
            'neg_delta':b['neg']-a['neg'], 'wire_refresh_differences':changed_masks,
            'bytes_by_type':{k:dict(zip(('off','on'), v, strict=True)) for k,v in groups.items()},
            'worst_v1':min(rows, key=lambda r:r['v1_delta']),
            'worst_neg':min(rows, key=lambda r:r['neg_delta']), 'rows':rows}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('off','on','out'):
        p.add_argument('--'+k, type=Path, required=True)
    p.add_argument('--bit-depth', type=int, choices=(8, 10), default=10)
    a=p.parse_args()
    d=compare(a.off, a.on, a.bit_depth)
    a.out.write_text(json.dumps(d, indent=2)+'\n', encoding='utf8')
    print(json.dumps({k:v for k,v in d.items() if k!='rows'}))


if __name__=='__main__':
    main()
