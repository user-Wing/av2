#!/usr/bin/env python3
"""Native clip, independent DPB readback and fixed AVM for projected block RD."""
import argparse
import hashlib
import json
import math
import re
import subprocess
from pathlib import Path
from struct import pack

from m64_inter_breakdown import frame_sizes

FIXED_SHA = '110c7a30b2d429f1c75adb3340df149638929863eaaa241e3c3735f3e6b7c1ac'
TRACE = re.compile(r'dual-ref frame=(\d+) logical=(\d+) d0=(\d+) d1=(\d+) refresh=(\d+) '
                   r'rank0=(\d+) rank1=(\d+) odd_rank0=(\d+) odd_rank1=(\d+)')


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def make_clip(path, width, height, frames, depth=10, chroma='420'):
    def pattern(x, y, p, theme):
        if theme == 0:
            return 490+round(167*math.sin(.49*x+.32*y+.41*p)+106*math.cos(.71*x-.23*y+p))
        if theme == 1:
            return 520+round(121*math.cos(.18*x+.82*y+.55*p)+144*math.sin(-.41*x+.21*y-p))
        return 532+round(153*math.sin(.64*x+.12*y+.7*p)+95*math.cos(.15*x-.37*y+p))

    images = []
    for phase in range(4):
        buf = bytearray()
        for p in range(3):
            scale = 2 if p and chroma == '420' else 1
            for y in range(height//scale):
                for x in range(width//scale):
                    left = x*scale < 64
                    theme = 0 if phase == 0 or (left and phase >= 2) else 1 if left else 2
                    shift = (0 if phase < 2 or not left else .25 if phase == 2 else .50) / scale
                    sample = pattern(x+shift,y,p,theme)
                    if depth == 8:
                        buf.append(sample >> 2)
                    else:
                        buf += pack('<H',sample)
        images.append(bytes(buf))
    with path.open('wb') as f:
        fourcc = chroma + ('p10' if depth == 10 else '')
        f.write(f'YUV4MPEG2 W{width} H{height} F24000:1001 Ip A0:0 C{fourcc}\n'.encode())
        for i in range(frames):
            f.write(b'FRAME\n'+images[i%4])


def verify_trace(rows, wire, period):
    assert len(rows) == len(wire), f'{len(rows)} complete traces for {len(wire)} wire frames'
    for i, (trace,obu) in enumerate(zip(rows,wire,strict=True)):
        f,n,d0,d1,refresh,r0,r1,o0,o1 = trace
        assert i == f
        if not i:
            assert n == d0 == d1 == refresh == r0 == r1 == o0 == o1 == 0
            continue
        assert n == obu['logical_reference_count']
        assert (d0,d1) == tuple((([i-j for j in obu['reference_display_indices']])+[0])[:2])
        assert d0 == 1 and refresh == obu['refresh_mask'] == (1 if i%period else 3)
        assert (n == 2) == (i >= period+2 and i%period != 1)
        assert o0 <= r0 and o1 <= r1 and (n == 2 or r1 == o0 == o1 == 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--encoder',type=Path,required=True)
    ap.add_argument('--decoder',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--formats',action='store_true',help='also test native 8b420 and 10b444')
    args = ap.parse_args()
    enc,dec,out = args.encoder.resolve(),args.decoder.resolve(),args.out.resolve()
    out.mkdir(parents=True)
    summary = {'status':'RUNNING','encoder_sha256':sha(enc),'decoder_sha256':sha(dec),'cases':[]}
    result = out/'result.json'

    def save():
        result.write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')

    def invoke(argv, d, label):
        with (d/f'{label}.log').open('wb') as out_log, (d/f'{label}.stderr.log').open('wb') as err_log:
            subprocess.run([str(x) for x in argv],check=True,stdout=out_log,stderr=err_log,timeout=600)

    save()
    try:
        assert summary['decoder_sha256'] == FIXED_SHA, 'wrong AVM oracle'
        cases = [('aligned-wrap',128,64,260,4,'fixed',10,'420'),
                 ('with-partial-SB',152,120,12,4,'adaptive',10,'420')]
        if args.formats:
            cases += [('8b420',128,128,12,4,'adaptive',8,'420'),
                      ('10b444',152,120,12,4,'adaptive',10,'444')]
        for name,w,h,n,period,part,depth,chroma in cases:
            d = out/name
            d.mkdir()
            source = d/'input.y4m'
            make_clip(source,w,h,n,depth,chroma)
            entry = {'name':name,'width':w,'height':h,'frames':n,'partition':part,
                     'bit_depth':depth,'chroma':chroma,'period':period,'input_sha256':sha(source),'status':'RUNNING'}
            summary['cases'].append(entry)
            save()
            stream,native,decoded = [d/x for x in ('stream.obu','native.yuv','fixed.yuv')]
            cmd = [enc,'--input',source,'--output',stream,'--export-recon',native,'--frames',n,'--qp',100,
                   '--threads',1,'--pred-structure','low-delay-p','--intra-select','adaptive',
                   '--partition-select',part,'--rd-mode','pruned','--deterministic','--motion-opt','quarter',
                   '--entropy-adapt','on','--dual-ref-period',period,'--dual-ref-policy','block']
            invoke(cmd,d,'encode')
            traces = [tuple(map(int,m)) for m in TRACE.findall((d/'encode.log').read_text(encoding='utf-8',errors='replace'))]
            wire = frame_sizes(stream.read_bytes(),(w,h,depth))
            assert len(wire) == n
            verify_trace(traces,wire,period)
            invoke([dec,'--rawvideo','--summary',f'--output-bit-depth={depth}','-o',decoded,stream],d,'fixed')
            frame_bytes = 3*w*h*(1 if depth == 8 else 2)//(2 if chroma == '420' else 1)
            assert decoded.stat().st_size == native.stat().st_size == frame_bytes*n
            entry.update(rank_totals=[sum(row[i] for row in traces) for i in (5,6)],
                         odd_totals=[sum(row[i] for row in traces) for i in (7,8)],
                         stream_sha256=sha(stream),native_sha256=sha(native),fixed_sha256=sha(decoded),
                         traces=traces,bytes=stream.stat().st_size)
            assert entry['native_sha256'] == entry['fixed_sha256'], 'fixed full recon mismatch'
            assert min(entry['rank_totals']) > 0, 'no accepted secondary candidate'
            entry['status'] = 'PASS_EXACT'
            print(name, entry['rank_totals'], entry['odd_totals'], flush=True)
            save()
        assert any(sum(c['odd_totals']) for c in summary['cases']), 'no accepted odd Q3 component'
        summary['status'] = 'PASS_NATIVE_EXACT'
    except (AssertionError,ValueError,OSError,subprocess.SubprocessError) as exc:
        summary.update(status='FAIL',error=repr(exc))
        print(repr(exc), flush=True)
    save()
    return int(summary['status'] != 'PASS_NATIVE_EXACT')


if __name__ == '__main__':
    raise SystemExit(main())
