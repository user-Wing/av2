#!/usr/bin/env python3
"""Analyze VMAF ceiling on a shared late-scene window with independent sample SSE."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess

import numpy as np

from m63_inter_point import unpack_y4m
from m64_inter_breakdown import frame_sizes
from m73_anchor_compare import load, verify


def hashes(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def psnr(sse, n):
    return 10*math.log10(1023**2*n/sse) if sse else None


def study(dirs, raw_dir, *, expected_ibp=False):
    values = [load(d/'result.json') for d in dirs]
    a = values[0]
    for p in values:
        for k in ('input_sha256','width','height','frames','models','key_qp','dual_ref_cadence','dual_ref_period',
                  'dual_ref_policy','inter_fine','inter_tail','cdf_inherit','motion_opt','entropy_adapt','threads'):
            assert p.get(k)==a.get(k), k
        assert p['q']-p['anchor_qp']==a['q']-a['anchor_qp']
    assert sorted(v['q'] for v in values) == [v['q'] for v in values]
    w,h,n = (a[k] for k in ('width','height','frames'))
    sz = w*h
    pcount = (sz,sz//4,sz//4)
    dims = (w,h,10)
    raw_dir.mkdir()
    raw = raw_dir/'reference.yuv'
    source = unpack_y4m(Path(a['source']['path']), raw, w, h, n, expected_sha=a['input_sha256'])
    assert source['reference_sha256']==a['source']['reference_sha256'] and raw.stat().st_size==n*3*sz
    reference = np.memmap(raw,dtype='<u2',mode='r',shape=(n,3*sz//2))
    rows, initial = [], None
    for i,(d,p) in enumerate(zip(dirs,values,strict=True)):
        frames = verify(d,p)
        data = (d/'stream.obu').read_bytes()
        wire = frame_sizes(data,dims,expected_ibp=expected_ibp)
        first = data[:wire[1]['offset']]
        if initial is None:
            initial = first
        assert first==initial and len(wire)==n
        out = (raw_dir/f"{i:02d}-q{p['q']}.yuv").resolve()
        decoder = Path(p['tools']['decoder']['path'])
        assert hashes(decoder)==p['tools']['decoder']['sha256']
        subprocess.run([str(decoder), '--codec=av2', '--rawvideo', '--output-bit-depth=10',
                        '--threads=1', '-o', str(out), str((d/'stream.obu').resolve())],
                       check=True, timeout=180, stdout=subprocess.DEVNULL)
        assert hashes(out)==p['decoded_sha256'] and out.stat().st_size==n*3*sz
        dec = np.memmap(out,dtype='<u2',mode='r',shape=reference.shape)
        sse = [0,0,0]
        luma = []
        for r in range(n):
            assert frames[r]['frameNum']==wire[r]['display_index']==r
            offset = 0
            for plane, samples in enumerate(pcount):
                sl = slice(offset,offset+samples)
                diff = reference[r,sl].astype(np.int32)-dec[r,sl].astype(np.int32)
                s = int(np.sum(diff*diff,dtype=np.int64))
                if plane == 0 and r: luma.append(psnr(s,samples))
                if r: sse[plane] += s
                offset += samples
        rows.append({'q':p['q'],'anchor_qp':p['anchor_qp'],'inter_near':p.get('inter_near','off'),'bytes':p['bytes'],
                     'p_bytes':p['bytes']-wire[0]['bytes'], 'v1':p['v1'],'neg':p['neg'],
                     'V1_frames_at_least_99_99':sum(f['metrics']['v1']>=99.99 for f in frames),
                     'P_PSNR_full_range_peak1023':{k:psnr(s,c*(n-1)) for k,s,c in zip('YUV',sse,pcount,strict=True)},
                     'P_luma_psnr_by_frame':luma})
    for r in rows:
        r['p_bytes_ratio']=r['p_bytes']/rows[0]['p_bytes']
    return {'status':'PASS_LATE_WINDOW_PHYSICAL_DISTORTION', 'frames':n, 'points':rows,
            'note':'This standalone clip restarts from the same KEY. Scorer saturation is not visual equivalence.'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--points',nargs='+',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--ibp', action='store_true', help='expect IBP in the sequence header')
    a = p.parse_args()
    data = study(a.points, a.out.with_suffix('.raw'), expected_ibp=a.ibp)
    a.out.write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(data))


if __name__=='__main__':
    main()
