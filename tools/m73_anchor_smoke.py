#!/usr/bin/env python3
"""Verify causal adaptive anchor decisions with native AV2 and a fixed AVM."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import struct
import subprocess

from m64_inter_breakdown import frame_sizes
from m69_block_ref_smoke import FIXED_SHA, TRACE, sha

ANCHOR = re.compile(r'anchor_cadence frame=(\d+) age=(\d+) reason=(\d+) mask=(\d+) '
                    r'src_q8=(\d+) last_q8=(\d+) long_q8=(\d+) qp=(\d+)')
NORMAL_Q, KEY_Q, ANCHOR_Q = 108, 76, 88


def make_input(path, w, h, n, depth, chroma, texture):
    scale = 1 << (depth - 8)
    with path.open('xb') as f:
        kind = chroma + ('p10' if depth == 10 else '')
        f.write(f'YUV4MPEG2 W{w} H{h} F24000:1001 Ip A0:0 C{kind}\n'.encode())
        images = {}
        for k in range(n):
            # Neutral -> cap; two successive changes just after cap -> early
            # stale-reference recovery; a smaller shift tests nominal policy.
            offset = 0 if k < 13 else 16 if k == 13 else 36 if k < 34 else 38
            if (offset, texture) not in images:
                picture = bytearray()
                for p in range(3):
                    s = 2 if p and chroma == '420' else 1
                    for y in range(h // s):
                        for x in range(w // s):
                            base = 128 + (offset if not p else 0)
                            if texture and p == 0:
                                base += ((x * 3 + y * 5 + (x // 12) * (y // 7)) % 71) - 35
                            v = base * scale
                            picture += struct.pack('<H', v) if depth == 10 else bytes([v])
                images[offset, texture] = picture
            f.write(b'FRAME\n')
            f.write(images[offset, texture])


def verify(rows, block, wire, source, recon, w, h, depth, chroma):
    """Recompute the committed-source signature and residency independently."""
    n = len(wire)
    assert len(rows) == len(block) == n
    read_sample = (lambda raw, i: raw[i]) if depth == 8 else (lambda raw, i: struct.unpack_from('<H',raw,2*i)[0])
    indices = [(2*y+1)*h//72*w+(2*x+1)*w//128 for y in range(36) for x in range(64)]
    want = len(indices) * (1 << (depth-8))
    frame_bytes = 3 * w * h * (2 if depth > 8 else 1) // (2 if chroma == '420' else 1)
    anchor, prev = None, None
    selected, reasons = [], Counter()
    with source.open('rb') as f, recon.open('rb') as r:
        f.readline()
        def at(i):
            r.seek(i*frame_bytes)
            raw = r.read(frame_bytes)
            assert len(raw) == frame_bytes
            return [read_sample(raw, x) for x in indices]
        for i, (row, refs, av2) in enumerate(zip(rows, block, wire, strict=True)):
            assert f.readline() == b'FRAME\n'
            raw = f.read(frame_bytes)
            assert len(raw) == frame_bytes
            cur = [read_sample(raw, x) for x in indices]
            src_sad = sum(abs(x-y) for x,y in zip(cur,prev)) if prev is not None else 0
            last_sad = sum(abs(x-y) for x,y in zip(cur,at(i-1))) if i else 0
            long_sad = sum(abs(x-y) for x,y in zip(cur,at(anchor))) if anchor is not None else 0
            age = i-anchor if anchor is not None else 0
            stale = long_sad >= last_sad + want
            if i == 0: reason, mask, qp = 0, 0, KEY_Q
            elif anchor is None: reason, mask = (2, 3) if i == 4 else (1, 1)
            elif age >= 8: reason, mask = 6, 3
            elif age >= 2 and src_sad >= 3*want and long_sad >= 4*want and stale: reason, mask = 4, 3
            elif age >= 4 and (2*src_sad >= want or stale): reason, mask = 5, 3
            else: reason, mask = 3, 1
            if i: qp = ANCHOR_Q if mask == 3 else NORMAL_Q
            assert row == (i, age, reason, mask, src_sad*256//want, last_sad*256//want, long_sad*256//want, qp), (row,i)
            two = anchor is not None and age > 1
            assert refs[:5] == (i, 0 if i == 0 else 2 if two else 1, int(i != 0), age if two else 0, mask)
            assert not i or av2['refresh_mask'] == mask
            assert av2['base_q_idx'] == qp + (48 if depth == 10 else 0)
            assert not i or av2['reference_display_indices'] == ([i-1, anchor] if two else [i-1])
            assert refs[7]<=refs[5] and refs[8]<=refs[6] and (two or refs[6]==refs[7]==refs[8]==0)
            reasons[reason] += 1
            if mask == 3:
                selected.append(i)
                anchor = i
            prev = cur
        assert not f.read(1)
    assert selected[0] == 4 and all(2 <= b-a <= 8 for a,b in zip(selected,selected[1:]))
    return selected, reasons


def run(args, folder, label, env):
    with (folder/(label+'.log')).open('xb') as out, (folder/(label+'.stderr.log')).open('xb') as err:
        subprocess.run([str(x) for x in args], stdout=out, stderr=err, env=env, check=True, timeout=900)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--encoder', type=Path, required=True)
    p.add_argument('--decoder', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True)
    encoder, decoder = a.encoder.resolve(strict=True), a.decoder.resolve(strict=True)
    env = dict(os.environ, SVT_AV2_ANCHOR_TRACE='1')
    report = {'status':'RUNNING', 'encoder_sha256':sha(encoder), 'fixed_avm_sha256':sha(decoder), 'cases':[]}
    try:
        assert report['fixed_avm_sha256'] == FIXED_SHA
        cfg = [('10b420-flat-wrap',72,72,260,10,'420',False),('8b420-cropped',152,120,40,8,'420',True),
               ('10b444-fine',152,120,40,10,'444',True)]
        for name,w,h,n,depth,chroma,texture in cfg:
            d = a.out / name
            d.mkdir()
            src, stream, native, fixed = [d/x for x in ('input.y4m','stream.obu','native.yuv','fixed.yuv')]
            make_input(src,w,h,n,depth,chroma,texture)
            command = [encoder,'--input',src,'--output',stream,'--export-recon',native,'--frames',n,
                       '--threads',1,'--pred-structure','low-delay-p','--intra-select','adaptive','--partition-select','adaptive',
                       '--rd-mode','pruned','--motion-opt','quarter','--entropy-adapt','on','--deterministic','--qp',NORMAL_Q,
                       '--key-qp',KEY_Q,'--anchor-qp',ANCHOR_Q,'--dual-ref-period',4,'--dual-ref-policy','block',
                       '--dual-ref-cadence','adaptive']
            if 'fine' in name: command += ['--inter-fine','rd']
            item = {'name':name,'status':'RUNNING','frames':n,'input_sha256':sha(src)}
            report['cases'].append(item)
            run(command, d, 'encode', env)
            rows = [tuple(map(int,m)) for m in ANCHOR.findall((d/'encode.stderr.log').read_text(errors='replace'))]
            refs = [tuple(map(int,m)) for m in TRACE.findall((d/'encode.log').read_text(errors='replace'))]
            wire = frame_sizes(stream.read_bytes(),(w,h,depth))
            assert len(wire) == n
            selected, reasons = verify(rows,refs,wire,src,native,w,h,depth,chroma)
            if not texture:
                assert selected[:3] == [4,12,14], selected
                assert any(i>=256 and refs[i][1]==2 for i in range(n))
            item.update(selected=selected, reasons=reasons, trace_q8=rows, stream_sha256=sha(stream))
            run([decoder,'--rawvideo','--summary',f'--output-bit-depth={depth}','-o',fixed,stream],d,'decode',env)
            assert fixed.stat().st_size == native.stat().st_size == n*3*w*h*(2 if depth==10 else 1)//(2 if chroma=='420' else 1)
            item.update(native_sha256=sha(native), fixed_sha256=sha(fixed))
            assert item['native_sha256'] == item['fixed_sha256'], f'fixed AVM mismatch: {name}'
            item['status'] = 'PASS_EXACT'
            print(name, selected[:10], sorted(reasons.items()), flush=True)
        report['status']='PASS_ADAPTIVE_CADENCE_EXACT'
    except (AssertionError, OSError, ValueError, subprocess.SubprocessError) as e:
        report.update(status='FAIL',error=repr(e))
        print(repr(e),flush=True)
    (a.out/'result.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    return int(report['status']!='PASS_ADAPTIVE_CADENCE_EXACT')

if __name__=='__main__':
    raise SystemExit(main())
