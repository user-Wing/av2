#!/usr/bin/env python3
"""Compare scored fixed/adaptive cadence points at the same Q, not matched RD."""
import argparse
from collections import Counter
import json
from pathlib import Path

from m64_inter_breakdown import frame_sizes
from m69_block_ref_smoke import FIXED_SHA, sha
from m73_anchor_smoke import ANCHOR


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def verify(d, v):
    assert v['status'] == 'PASS_FIXED_DECODE_SCORED' and v['decoder_exact']
    assert v['internal_sha256'] == v['decoded_sha256']
    assert sha(d/'stream.obu') == v['stream_sha256']
    # The native decoder path and hash in each result must agree, not merely
    # the bytes of two internal encoded streams.
    assert v['tools']['decoder']['sha256'].lower() == FIXED_SHA
    assert sha(d/'metrics.json') == v['metrics_sha256']
    m = load(d/'metrics.json')['frames']
    assert len(m) == v['frames']
    return m


def compare(fixed, adaptive, width, height, depth):
    f, a = (load(d/'result.json') for d in (fixed,adaptive))
    for k in ('input_sha256','frames','q','anchor_qp','key_qp','motion_opt','models','inter_fine',
              'entropy_adapt','dual_ref_period','dual_ref_policy','inter_skip','ref_period','width','height'):
        assert a[k] == f[k], k
    assert a['dual_ref_cadence'] == 'adaptive' and f.get('dual_ref_cadence','fixed') == 'fixed'
    af, aa = verify(fixed, f), verify(adaptive, a)
    x, y = (frame_sizes((d/'stream.obu').read_bytes(), (width,height,depth)) for d in (fixed,adaptive))
    r = [tuple(map(int,m)) for m in ANCHOR.findall((adaptive/'encode.log').read_text(errors='replace'))]
    assert len(x) == len(y) == len(r) == f['frames']
    assert [i for i,*_ in r] == list(range(f['frames']))
    aset, fset, last = [], [], None
    rows = []
    for j, (v, w, z, mf, ma) in enumerate(zip(x,y,r,af,aa,strict=True)):
        i,age,reason,mask,src,near,long,qp = z
        assert i == j == mf['frameNum'] == ma['frameNum']
        assert w['base_q_idx'] == qp + (48 if depth == 10 else 0)
        if i:
            assert w['refresh_mask'] == mask and age == (i-last if last is not None else 0)
            assert w['reference_display_indices'] == ([i-1,last] if age > 1 else [i-1])
            if v['refresh_mask'] == 3: fset.append(i)
            if mask == 3:
                aset.append(i)
                last = i
        rows.append({'i':i,'fixed_bytes':v['bytes'],'adaptive_bytes':w['bytes'],'fixed_refresh':v['refresh_mask'],
                     'adaptive_mask':mask,'reason':reason,'age':age,'source_q8':src,'last_q8':near,'long_q8':long,
                     'v1_delta':ma['metrics']['v1']-mf['metrics']['v1'],
                     'neg_delta':ma['metrics']['neg']-mf['metrics']['neg']})
    assert sum(t['fixed_bytes'] for t in rows) == f['bytes']
    assert sum(t['adaptive_bytes'] for t in rows) == a['bytes']
    measure = lambda p: {k:p[k] for k in ('bytes','v1','neg','decoded_sha256','stream_sha256')}
    return {'status':'DIAGNOSTIC_SAME_Q_SHORT_WINDOW','fixed':measure(f),'adaptive':measure(a),
            'fixed_path':str(fixed),'adaptive_path':str(adaptive),'fixed_anchors':fset,'adaptive_anchors':aset,
            'reasons':dict(Counter(t[2] for t in r)),'adaptive_bytes_over_fixed':a['bytes']/f['bytes'],
            'v1_delta':a['v1']-f['v1'],'neg_delta':a['neg']-f['neg'],
            'worst_v1':min(rows,key=lambda t:t['v1_delta']),'worst_neg':min(rows,key=lambda t:t['neg_delta']),
            'rows':rows}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fixed',type=Path,required=True)
    p.add_argument('--adaptive',type=Path,required=True)
    p.add_argument('--width',type=int,required=True)
    p.add_argument('--height',type=int,required=True)
    p.add_argument('--depth',type=int,default=10)
    p.add_argument('--out',type=Path,required=True)
    a = p.parse_args()
    s = compare(a.fixed,a.adaptive,a.width,a.height,a.depth)
    a.out.write_text(json.dumps(s,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:s[k] for k in ('fixed_anchors','adaptive_anchors','adaptive_bytes_over_fixed','v1_delta','neg_delta')}))

if __name__ == '__main__':
    main()
