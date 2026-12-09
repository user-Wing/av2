#!/usr/bin/env python3
"""Native 16x16 projected inter with mixed modes and nonzero residuals."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess

from m64_inter_breakdown import frame_sizes
from m69_block_ref_smoke import FIXED_SHA, TRACE, sha, verify_trace

FINE = re.compile(r'inter_fine_projected hint=(\d+) rank0=(\d+) rank1=(\d+) '
                  r'odd0=(\d+) odd1=(\d+) nz0=(\d+) nz1=(\d+) mixed=(\d+)')


def make_source(path, w, h, frames, depth, chroma):
    with path.open('xb') as f:
        fourcc = chroma + ('p10' if depth == 10 else '')
        f.write(f'YUV4MPEG2 W{w} H{h} F24000:1001 Ip A0:0 C{fourcc}\n'.encode())
        cache = {}
        for n in range(frames):
            phase = n % 4
            f.write(b'FRAME\n')
            if phase in cache:
                f.write(cache[phase])
                continue
            image = bytearray()
            for plane in range(3):
                step = 2 if plane and chroma == '420' else 1
                samples = bytearray()
                for y in range(h // step):
                    ly = y * step
                    for x in range(w // step):
                        lx = x * step
                        bx, by = lx // 16, ly // 16
                        motion_x = ((bx * 5 + by * 3) % 13 - 6) * phase / 2
                        motion_y = ((bx * 3 + by * 5) % 11 - 5) * phase / 2
                        # The left part returns to the anchor's texture after a
                        # discontinuity. Right retains the latest theme; a few
                        # quadrants deliberately have no good inter predictor.
                        theme = int((lx < 128 and phase == 1) or (lx >= 128 and phase >= 1))
                        theme += 2 * ((lx // 32 + ly // 32 + phase) % 7 == 0)
                        px = x + motion_x / step
                        py = y + motion_y / step
                        v = 508 + 190 * math.sin((.29 + .12 * theme) * px + .41 * py + .3 * plane)
                        v += 119 * math.cos(.58 * px - (.32 + .09 * theme) * py)
                        v += 29 * math.sin(.11 * x + .19 * y + .8 * phase)
                        value = min(1023, max(0, round(v)))
                        samples += struct.pack('<H', value) if depth == 10 else bytes((value >> 2,))
                image += samples
            cache[phase] = image
            f.write(image)


def invoke(args, cwd, name, env):
    with (cwd / (name + '.log')).open('xb') as out, (cwd / (name + '.stderr.log')).open('xb') as err:
        subprocess.run(list(map(str, args)), stdout=out, stderr=err, check=True, env=env, timeout=900)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--encoder', type=Path, required=True)
    p.add_argument('--decoder', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--formats', action='store_true')
    p.add_argument('--wrap', action='store_true', help='continue mixed-cropped through display index 259')
    a = p.parse_args()
    a.out.mkdir(parents=True)
    encoder, decoder = a.encoder.resolve(strict=True), a.decoder.resolve(strict=True)
    status = {'status': 'RUNNING', 'encoder_sha256': sha(encoder), 'decoder_sha256': sha(decoder), 'cases': []}
    env = dict(os.environ, SVT_AV2_INTER_FINE_TRACE='1')
    cases = [('mixed-cropped', 216, 184, 260 if a.wrap else 16, 10, '420')]
    if a.formats:
        cases += [('8b420', 192, 128, 12, 8, '420'), ('10b444', 152, 120, 12, 10, '444')]
    try:
        assert status['decoder_sha256'] == FIXED_SHA
        for name, w, h, n, depth, chroma in cases:
            d = a.out / name
            d.mkdir()
            source, stream, native, decoded = [d / x for x in ('input.y4m', 'stream.obu', 'native.yuv', 'fixed.yuv')]
            row = {'name': name, 'geometry': [w,h,n,depth,chroma], 'status':'RUNNING'}
            status['cases'].append(row)
            make_source(source, w, h, n, depth, chroma)
            cmd = [encoder, '--input', source, '--output', stream, '--export-recon', native, '--frames', n,
                   '--qp', 98, '--key-qp', 76, '--anchor-qp', 88, '--threads', 1,
                   '--pred-structure', 'low-delay-p', '--intra-select', 'adaptive', '--partition-select', 'adaptive',
                   '--rd-mode', 'pruned', '--deterministic', '--motion-opt', 'quarter', '--entropy-adapt', 'on',
                   '--dual-ref-period', 4, '--dual-ref-policy', 'block', '--inter-fine', 'rd']
            invoke(cmd, d, 'encode', env)
            wire = frame_sizes(stream.read_bytes(), (w,h,depth))
            coarse = [tuple(map(int,m)) for m in TRACE.findall((d/'encode.log').read_text(errors='replace'))]
            verify_trace(coarse, wire, 4)
            fine = [tuple(map(int,m)) for m in FINE.findall((d/'encode.stderr.log').read_text(errors='replace'))]
            display = [m[0] for m in coarse if m[1] == 2]
            assert [m[0] for m in fine] == [i & 255 for i in display]
            if n > 256:
                assert any(i > 256 and sum(row[5:7]) > 0 for i, row in zip(display, fine, strict=True))
            sums = [sum(x[i] for x in fine) for i in range(1, 8)]
            row.update(input_sha256=sha(source), stream_sha256=sha(stream), fine_trace=fine,
                       rank=sums[:2], odd=sums[2:4], nonzero=sums[4:6], mixed_sb=sums[6])
            invoke([decoder, '--rawvideo', '--summary', f'--output-bit-depth={depth}', '-o', decoded, stream], d, 'decode', env)
            length = 3*w*h*n*(2 if depth == 10 else 1)//(2 if chroma == '420' else 1)
            assert native.stat().st_size == decoded.stat().st_size == length
            row.update(native_sha256=sha(native), fixed_sha256=sha(decoded))
            assert row['fixed_sha256'] == row['native_sha256'], f'pixel mismatch {name}'
            assert sum(row['nonzero']) > 0, f'no committed projected fine residual: {name}'
            print(name, 'rank/odd/nonzero/mixed', row['rank'], row['odd'], row['nonzero'], row['mixed_sb'], flush=True)
            row['status'] = 'PASS_EXACT'
        # Synthetic matrix gates native residual and mixed geometry. Both ranks
        # and odd Q3 are gated independently on the scored 1080p footage.
        assert sum(row['mixed_sb'] for row in status['cases']) > 0
        status['status'] = 'PASS_NATIVE_PROJECTED_FINE'
    except (AssertionError, OSError, ValueError, subprocess.SubprocessError) as exc:
        status.update(status='FAIL', error=repr(exc))
        print(repr(exc), flush=True)
    (a.out / 'result.json').write_text(json.dumps(status, indent=2)+'\n', encoding='utf-8')
    return int(status['status'] != 'PASS_NATIVE_PROJECTED_FINE')


if __name__ == '__main__':
    raise SystemExit(main())
