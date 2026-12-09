#!/usr/bin/env python3
"""Audit matched-input, same-quantizer residual-tail pilots without claiming matched RD."""
import argparse
import json
from pathlib import Path
import re

from m64_inter_breakdown import frame_sizes
from m73_anchor_compare import load, verify
from m74_tail_smoke import trace

FORWARD = re.compile(r'rd frame=(\d+) mode=\d+ candidates=(\d+) forward=(\d+)')


def compare(off, on):
    a, b = (load(x/'result.json') for x in (off,on))
    for k in ('input_sha256','frames','q','anchor_qp','key_qp','motion_opt','models','inter_fine','entropy_adapt',
              'dual_ref_period','dual_ref_policy','inter_skip','ref_period','width','height'):
        assert a[k] == b[k], k
    assert b['inter_tail'] == 'rd' and a.get('inter_tail','off') == 'off'
    cadence = a.get('dual_ref_cadence','fixed')
    assert cadence == b.get('dual_ref_cadence','fixed') and cadence in ('fixed','adaptive')
    met_a, met_b = verify(off,a), verify(on,b)
    geom = (a['width'],a['height'],10)
    data_a, data_b = ((x/'stream.obu').read_bytes() for x in (off,on))
    wa, wb = (frame_sizes(x,geom) for x in (data_a,data_b))
    assert len(wa)==len(wb)==a['frames']
    assert wa[1]['offset']==wb[1]['offset']
    assert data_a[:wa[1]['offset']]==data_b[:wb[1]['offset']], 'common KEY changed'
    assert sum(f['bytes'] for f in wa)==a['bytes'] and sum(f['bytes'] for f in wb)==b['bytes']
    clips = []
    for i,(x,y,ma,mb) in enumerate(zip(wa,wb,met_a,met_b,strict=True)):
        assert i==x['display_index']==y['display_index']==ma['frameNum']==mb['frameNum']
        if cadence == 'fixed':
            assert x['refresh_mask']==y['refresh_mask'] and x['base_q_idx']==y['base_q_idx']
        else:
            for row, point in ((x,a),(y,b)):
                expected_q = point['key_qp'] if not i else point['anchor_qp'] if row['refresh_mask'] & 2 else point['q']
                assert row['base_q_idx']==expected_q+48
        clips.append({'i':i,'off_bytes':x['bytes'],'on_bytes':y['bytes'],
                      'refresh_off':x['refresh_mask'],'refresh_rd':y['refresh_mask'],
                      'base_q_off':x['base_q_idx'],'base_q_rd':y['base_q_idx'],
                      'v1_delta':mb['metrics']['v1']-ma['metrics']['v1'],
                      'neg_delta':mb['metrics']['neg']-ma['metrics']['neg']})
    logs=[(d/'encode.log').read_text(errors='replace') for d in (off,on)]
    tc=trace(logs[1],a['frames'])
    xa,xb=([tuple(map(int,x)) for x in FORWARD.findall(text)] for text in logs)
    # Combined diagnostic stderr/stdout can interleave; don't pass an incomplete
    # forward count as full evidence (tail trace cannot be incomplete).
    ops={}
    for name, rows in (('off',xa),('rd',xb)):
        if sorted(i for i,_,_ in rows)==list(range(a['frames'])):
            ops[name]={'candidates':sum(x[1] for x in rows if x[0]), 'forward_calls':sum(x[2] for x in rows if x[0])}
    point=lambda q:{k:q[k] for k in ('bytes','v1','neg','stream_sha256','decoded_sha256')}
    common=wa[1]['offset']
    return {'status':'DIAGNOSTIC_SAME_QUANTIZERS_ONLY','paths':[str(off),str(on)],'off':point(a),'rd':point(b),
            'cadence':cadence,'refresh_diff_count':sum(t['refresh_off']!=t['refresh_rd'] for t in clips),
            'p_anchors_off':sum(t['refresh_off']==3 for t in clips[1:]),
            'p_anchors_rd':sum(t['refresh_rd']==3 for t in clips[1:]),
            'common_key_bytes':common,'total_byte_ratio':b['bytes']/a['bytes'],
            'p_byte_ratio':(b['bytes']-common)/(a['bytes']-common),'v1_delta':b['v1']-a['v1'],
            'neg_delta':b['neg']-a['neg'],'worst_v1':min(clips,key=lambda x:x['v1_delta']),
            'worst_neg':min(clips,key=lambda x:x['neg_delta']),'tail':tc,'diagnostic_P_ops':ops,'frames':clips}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--off',type=Path,required=True)
    p.add_argument('--rd',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    s=compare(a.off,a.rd)
    a.out.write_text(json.dumps(s,indent=2)+'\n',encoding='utf8')
    print(json.dumps({k:s[k] for k in ('total_byte_ratio','p_byte_ratio','v1_delta','neg_delta','diagnostic_P_ops')}, indent=2))

if __name__=='__main__':
    main()
