#!/usr/bin/env python3
"""Read independent fixed-decoder/score manifests and attribute bounded DRL0 trials."""
import argparse
import json
from pathlib import Path

from m64_inter_breakdown import frame_sizes
from m73_anchor_compare import load, verify
from m78_near_smoke import Case, FIELDS, NEAR, verify_near_trace


def compare(off, on):
    a, b = (load(d / 'result.json') for d in (off, on))
    assert a.get('inter_near', 'off') == 'off' and b['inter_near'] == 'rd'
    keys = ('frames', 'width', 'height', 'fps', 'input_sha256', 'threads', 'q', 'key_qp', 'anchor_qp',
            'motion_opt', 'entropy_adapt', 'dual_ref_period', 'dual_ref_policy', 'dual_ref_cadence', 'inter_fine',
            'inter_skip', 'inter_tail', 'cdf_inherit', 'preset', 'models', 'source', 'mode')
    for k in keys:
        assert a.get(k) == b.get(k), k
    for tool in ('decoder', 'vmaf'):
        assert a['tools'][tool]['sha256'] == b['tools'][tool]['sha256'], tool
    metrics = [verify(d, r) for d, r in ((off, a), (on, b))]
    streams = [(d / 'stream.obu').read_bytes() for d in (off, on)]
    w, h, n = (a[k] for k in ('width', 'height', 'frames'))
    depth = a['source']['bit_depth']
    wire = [frame_sizes(data, (w, h, depth)) for data in streams]
    assert streams[0][:wire[0][1]['offset']] == streams[1][:wire[1][1]['offset']], 'changed KEY'
    assert all(len(s) == n for s in wire)
    # Runner combines stdout and stderr; byte-complete records may start
    # immediately after a partial progress line from the other stream.
    log = (on / 'encode.log').read_text(encoding='utf-8', errors='replace')
    trace = [dict(zip(FIELDS, map(int, m.groups()), strict=True)) for m in NEAR.finditer(log)]
    verify_near_trace(trace, wire[1], Case('live', w, h, n, depth), True)
    rows = []
    for i, (x, y, ma, mb) in enumerate(zip(*wire, *metrics, strict=True)):
        assert ma['frameNum'] == mb['frameNum'] == x['display_index'] == y['display_index'] == i
        assert x['cdf_inherit'] == y['cdf_inherit'] == bool(i and a.get('cdf_inherit') == 'on')
        for f in (x, y):
            q = (a['key_qp'] or a['q']) if not i else a['anchor_qp'] if f['refresh_mask'] & 2 else a['q']
            assert f['base_q_idx'] == q + (48 if depth == 10 else 0), (i, q)
        rows.append({'frame': i, 'off_bytes': x['bytes'], 'on_bytes': y['bytes'],
                     'v1_delta': mb['metrics']['v1'] - ma['metrics']['v1'],
                     'neg_delta': mb['metrics']['neg'] - ma['metrics']['neg'],
                     'changed_refresh': x['refresh_mask'] != y['refresh_mask'],
                     'changed_refs': x.get('reference_display_indices') != y.get('reference_display_indices'),
                     'near': trace[i - 1] if i else None})
    changed_masks = sum(r['changed_refresh'] for r in rows)
    changed_refs = sum(r['changed_refs'] for r in rows)
    if a.get('dual_ref_cadence', 'fixed') == 'fixed' and a.get('dual_ref_policy') == 'block':
        assert not changed_masks and not changed_refs
    assert sum(r['off_bytes'] for r in rows) == a['bytes'] and sum(r['on_bytes'] for r in rows) == b['bytes']
    return {'status': 'PASS_FIXED_DECODE_NEAR_COMPARISON', 'scope': 'Measured equal-Q path, not matched quality by definition.',
            'off': {k: a[k] for k in ('bytes', 'v1', 'neg', 'stream_sha256', 'decoded_sha256')},
            'on': {k: b[k] for k in ('bytes', 'v1', 'neg', 'stream_sha256', 'decoded_sha256')},
            'bytes_ratio_on_over_off': b['bytes'] / a['bytes'],
            'p_bytes_ratio_on_over_off': (b['bytes'] - rows[0]['on_bytes']) / (a['bytes'] - rows[0]['off_bytes']),
            'v1_delta': b['v1'] - a['v1'], 'neg_delta': b['neg'] - a['neg'],
            'wire_refresh_differences': changed_masks, 'wire_reference_differences': changed_refs,
            'totals': {k: sum(t[k] for t in trace) for k in trace[0] if k != 'hint'},
            'worst_v1': min(rows, key=lambda r: r['v1_delta']), 'worst_neg': min(rows, key=lambda r: r['neg_delta']),
            'rows': rows}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('off', 'on', 'out'):
        p.add_argument('--' + k, type=Path, required=True)
    a = p.parse_args()
    value = compare(a.off, a.on)
    with a.out.open('x', encoding='utf-8') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps({k: v for k, v in value.items() if k != 'rows'}))


if __name__ == '__main__':
    main()
