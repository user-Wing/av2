#!/usr/bin/env python3
"""Compare real full-clip quality restoration points; never extrapolate."""
import argparse
import json
from math import exp, log
from pathlib import Path

from m64_inter_breakdown import frame_sizes
from m73_anchor_compare import load, verify


def run(base, points, feature='tail'):
    all_configs = [base, *points]
    manifests = [load(r/'result.json') for r in all_configs]
    ref, *values = manifests
    for a in values:
        for k in ('frames','width','height','input_sha256','key_qp','dual_ref_period','dual_ref_policy',
                  'dual_ref_cadence','inter_fine','motion_opt','models','entropy_adapt','inter_skip','preset'):
            assert a.get(k)==ref.get(k), k
        target = 'inter_' + feature
        assert a.get(target) == 'rd'
        for k in ('cdf_inherit', 'inter_tail', 'inter_near'):
            if k != target:
                assert a.get(k, 'off') == ref.get(k, 'off'), k
        for t in ('decoder', 'vmaf'):
            assert a['tools'][t]['sha256'] == ref['tools'][t]['sha256'], t
        if feature == 'near':
            assert a['anchor_qp'] == ref['anchor_qp']
    assert ref.get('inter_' + feature, 'off') == 'off'
    all_frames, key_data, audit = [], [], []
    for d,a in zip(all_configs,manifests,strict=True):
        m=verify(d,a)
        data=(d/'stream.obu').read_bytes()
        wire=frame_sizes(data,(a['width'],a['height'],10))
        assert len(wire)==a['frames']==len(m)
        key_data.append(data[:wire[1]['offset']]); all_frames.append(m)
        for w in wire:
            q=(a['key_qp'] if not w['display_index'] else a['anchor_qp'] if w['refresh_mask'] & 2 else a['q'])
            assert w['base_q_idx']==q+48
        assert sum(w['bytes'] for w in wire)==a['bytes']
        audit.append(wire)
    assert all(k==key_data[0] for k in key_data)
    keys=('q','anchor_qp','key_qp','bytes','v1','neg','stream_sha256','decoded_sha256')
    out={'status':'MEASURED_FULL_CLIP_RESTORATION_POINTS','feature':feature,'frames':ref['frames'],
         'base':{k:ref[k] for k in keys},'real':[], 'metrics':{},
         'note':'Each score bracket is local; this is not formal BD rate or an AOM comparison.'}
    for a, per_frame, wire in zip(values,all_frames[1:],audit[1:],strict=True):
        p={k:a[k] for k in keys}
        p.update(bytes_ratio=a['bytes']/ref['bytes'], delta_v1=a['v1']-ref['v1'], delta_neg=a['neg']-ref['neg'],
                 refresh_diff=sum(x['refresh_mask']!=y['refresh_mask'] for x,y in zip(audit[0],wire,strict=True)))
        p['worst_frame']={}
        for met in ('v1','neg'):
            v,i=min((y['metrics'][met]-x['metrics'][met],x['frameNum'])
                    for x,y in zip(all_frames[0],per_frame,strict=True))
            p['worst_frame'][met]={'i':i,'delta':v}
        p['dominates_both']=p['bytes_ratio']<1 and p['delta_v1']>=0 and p['delta_neg']>=0
        out['real'].append(p)
    for metric in ('v1','neg'):
        target=ref[metric]
        ordered=sorted(values,key=lambda p:p['bytes'])
        brackets=[]
        for lo,hi in zip(ordered[:-1],ordered[1:],strict=True):
            if lo[metric] <= target <= hi[metric] and hi[metric]>lo[metric]:
                t=(target-lo[metric])/(hi[metric]-lo[metric]); b=exp(log(lo['bytes'])*(1-t)+log(hi['bytes'])*t)
                brackets.append({'lo':{k:lo[k] for k in ('q','anchor_qp','bytes',metric)},
                                 'hi':{k:hi[k] for k in ('q','anchor_qp','bytes',metric)},
                                 'matched_bytes_estimate':b,'ratio':b/ref['bytes']})
        out['metrics'][metric]={'target':target,'brackets':brackets,'extrapolation':False}
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,required=True)
    feature = p.add_mutually_exclusive_group(required=True)
    feature.add_argument('--tail',type=Path,nargs='+')
    feature.add_argument('--near',type=Path,nargs='+')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    r=run(a.base,a.tail if a.tail else a.near,'tail' if a.tail else 'near')
    a.out.write_text(json.dumps(r,indent=2)+'\n',encoding='utf8')
    print(json.dumps(r,indent=2))


if __name__=='__main__':
    main()
