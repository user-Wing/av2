#!/usr/bin/env python3
"""Fixed AVM pixel test of actual KEY/P CfL use, not a rate/quality benchmark."""
import argparse
import json
import os
from pathlib import Path
from random import Random
import re
import struct

from m64_inter_breakdown import frame_sizes
from m69_block_ref_smoke import FIXED_SHA, sha
from m71_projected_fine_smoke import invoke

TRACE = re.compile(r'video_cfl kind=(P|KEY) hint=(\d+) trials=(\d+) wins=(\d+) implicit=(\d+) saved_q12=(\d+)')


def make_source(path, width, height, count):
    # Opposite-sign, frame-varying correlations, and temporal discontinuity.
    # Chroma samples inherit only part of luma's pattern; this leaves residuals.
    with path.open('xb') as f:
        f.write(f'YUV4MPEG2 W{width} H{height} F24:1 Ip A0:0 C420p10\n'.encode())
        for t in range(count):
            rng = Random(83921 + t)
            sw, sh = width // 2, height // 2
            ac = [rng.randrange(-330, 331) for _ in range(sw * sh)]
            luma = [512 + ac[y//2*sw+x//2] + ((x ^ y) & 1)*11 - 5
                    for y in range(height) for x in range(width)]
            u = [512 + (v * (7 - t % 3)) // 8 + rng.randrange(-9, 10) for v in ac]
            v = [512 - (v * (6 + t % 3)) // 8 + rng.randrange(-9, 10) for v in ac]
            f.write(b'FRAME\n')
            f.write(struct.pack(f'<{len(luma)+len(u)+len(v)}H', *luma, *u, *v))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('encoder', 'decoder', 'out'):
        p.add_argument(f'--{name}', required=True, type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True)
    dec, enc = a.decoder.resolve(strict=True), a.encoder.resolve(strict=True)
    if sha(dec) != FIXED_SHA:
        p.error('wrong fixed oracle')
    report = {'encoder_sha256': sha(enc), 'decoder_sha256': sha(dec), 'cases': {}}
    for w, h, n in ((72, 72, 6), (152, 120, 8)):
        dest = a.out / f'{w}x{h}'
        dest.mkdir()
        source = dest / 'source.y4m'
        make_source(source, w, h, n)
        rows = report['cases'][dest.name] = {}
        prefixes = {}
        for scope in ('off', 'signal', 'p', 'key', 'all'):
            d = dest / scope
            d.mkdir()
            stream, native, decoded = (d / x for x in ('stream.obu', 'native.yuv', 'fixed.yuv'))
            env = dict(os.environ, SVT_AV2_VIDEO_CFL=scope, SVT_AV2_VIDEO_CFL_TRACE='1')
            command = [enc, '--input', source, '--output', stream, '--export-recon', native,
                       '--frames', n, '--qp', 104, '--key-qp', 76, '--anchor-qp', 88, '--threads', 1,
                       '--pred-structure', 'low-delay-p', '--intra-select', 'adaptive',
                       '--partition-select', 'adaptive', '--rd-mode', 'pruned', '--deterministic',
                       '--motion-opt', 'quarter', '--entropy-adapt', 'on', '--dual-ref-period', 4,
                       '--dual-ref-policy', 'block', '--inter-fine', 'rd', '--inter-tail', 'rd',
                       '--cdf-inherit', 'on', '--inter-near', 'rd']
            invoke(command, d, 'encode', env)
            data = stream.read_bytes()
            wire = frame_sizes(data, (w, h, 10), expected_cfl=scope != 'off')
            invoke([dec, '--rawvideo', '--output-bit-depth=10', '-o', decoded, stream], d, 'decode', env)
            assert native.stat().st_size == decoded.stat().st_size == w*h*n*3
            assert sha(native) == sha(decoded), f'pixel mismatch {w}x{h} {scope}'
            assert len(wire) == n and all(f['cdf_inherit'] for f in wire[1:])
            assert wire[0]['base_q_idx'] < 140 < wire[1]['base_q_idx']
            trace = [(r[0], *map(int, r[1:])) for r in TRACE.findall((d/'encode.stderr.log').read_text(encoding='utf-8'))]
            hints = ([('KEY', 0)] if scope in ('key', 'all') else []) + (
                [('P', i) for i in range(1, n)] if scope in ('p', 'all') else [])
            assert [r[:2] for r in trace] == hints
            prefixes[scope] = data[:wire[1]['offset']]
            rows[scope] = dict(bytes=len(data), p_bytes=sum(row['bytes'] for row in wire[1:]),
                               reconstruction_sha256=sha(decoded), stream_sha256=sha(stream), trace=trace,
                               wins=sum(r[3] for r in trace), implicit=sum(r[4] for r in trace))
        assert prefixes['signal'] == prefixes['p'] and prefixes['key'] == prefixes['all']
        assert rows['off']['reconstruction_sha256'] == rows['signal']['reconstruction_sha256']
        assert rows['p']['wins'] and rows['key']['wins'], (dest.name, rows)
        assert rows['p']['p_bytes'] < rows['signal']['p_bytes']
    (a.out/'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print('PASS_FIXED_DECODE_CFL_KEY_P_AND_IDENTICAL_KEY')


if __name__ == '__main__':
    main()
