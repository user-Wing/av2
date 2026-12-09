#!/usr/bin/env python3
"""Verify DRL0 near-RD with fixed AVM; report measured rank and odd-Q3 coverage."""
import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
from struct import pack
import subprocess

from m64_inter_breakdown import frame_sizes
from m69_block_ref_smoke import FIXED_SHA, TRACE as PROJECTED, make_clip, sha, verify_trace
from m71_projected_fine_smoke import invoke, make_source

FIELDS = ('hint', 'trials', 'accepts', 'rank0', 'rank1', 'odd', 'empty')
NEAR = re.compile(r'inter_near ' + ' '.join(k + r'=(\d+)' for k in FIELDS))


@dataclass(frozen=True)
class Case:
    name: str
    w: int
    h: int
    frames: int
    depth: int
    chroma: str = '420'
    fixed: bool = False
    block: bool = False
    inherit: bool = False
    fine_tail: bool = False
    retain: bool = False
    wrap: bool = False
    fine: bool = False
    qp: int = 98
    phase_motion: tuple[int, int, int] | None = None


CASES = (
    Case('8b420-single-motion', 192, 128, 12, 8, qp=132, phase_motion=(3, 3, 4)),
    Case('8b420-single', 192, 128, 24, 8, retain=True),
    Case('10b444-mixed-cropped', 216, 184, 24, 10, '444', block=True, inherit=True, fine_tail=True),
    Case('10b420-projected-odd', 256, 128, 12, 10, block=True, fine=True, qp=134, phase_motion=(9, 5, 3)),
    Case('10b420-projected-wrap', 128, 64, 260, 10, fixed=True, block=True, wrap=True),
)


def make_phase_motion(source, case):
    """Two textures switch affinity to LAST/LONG; spatial Q3 shifts vary by quadrant."""
    vx, vy, jitter = case.phase_motion
    w, h, depth = case.w, case.h, case.depth
    assert case.chroma == '420'
    images = []
    for phase in range(4):
        image = bytearray()
        for plane in range(3):
            scale = 1 if plane == 0 else 2
            for y in range(h // scale):
                ly = y * scale
                for x in range(w // scale):
                    lx = x * scale
                    left = lx < (w // 2 // 64) * 64
                    alt = case.block and ((left and phase == 1) or (not left and phase >= 1))
                    dx = (vx + jitter * ((lx // 32 + ly // 32) % 3 - 1)) * phase / 8
                    dy = (vy + jitter * ((lx // 32 + 2 * (ly // 32)) % 3 - 1)) * phase / 8
                    px, py = x + dx / scale, y + dy / scale
                    v = 508 + 165 * math.sin((.38 + .25 * alt) * px + .25 * py + .2 * plane)
                    v += 94 * math.cos(.53 * px - (.31 + .13 * alt) * py)
                    u = min(1023, max(0, round(v)))
                    image += bytes((u >> 2,)) if depth == 8 else pack('<H', u)
        images.append(image)
    with source.open('xb') as f:
        fourcc = '420p10' if depth == 10 else '420'
        f.write(f'YUV4MPEG2 W{w} H{h} F24000:1001 Ip A0:0 C{fourcc}\n'.encode())
        for i in range(case.frames):
            f.write(b'FRAME\n')
            f.write(images[i % 4])


def read_trace(path):
    rows = []
    for line in path.read_text(encoding='utf-8', errors='replace').splitlines():
        if not line.startswith('inter_near '):
            continue
        match = NEAR.fullmatch(line)
        assert match is not None, f'malformed near trace: {line!r}'
        rows.append(dict(zip(FIELDS, map(int, match.groups()), strict=True)))
    return rows


def verify_near_trace(rows, wire, case, enabled):
    if not enabled:
        assert not rows, 'disabled or frozen path emitted near-RD trace'
        return
    assert len(rows) == case.frames - 1, f'expected {case.frames - 1} P traces, got {len(rows)}'
    complete_sb = (case.w // 64) * (case.h // 64)
    for i, (r, p) in enumerate(zip(rows, wire[1:], strict=True), 1):
        assert r['hint'] == p['order_hint'] == (i & 255)
        assert 0 <= r['accepts'] == r['rank0'] + r['rank1'] <= r['trials'] <= 2 * complete_sb, (i, r)
        assert 0 <= r['odd'] <= r['accepts'], (i, r)
        if p['logical_reference_count'] != 2:
            assert r['rank1'] == r['odd'] == r['empty'] == 0, (i, r)


def compare_wire(a, b):
    for i, (x, y) in enumerate(zip(a, b, strict=True)):
        for k in ('display_index', 'order_hint', 'refresh_mask', 'base_q_idx', 'cdf_inherit', 'entropy_adaptation'):
            assert x[k] == y[k], (i, k)
        if i:
            assert x['reference_display_indices'] == y['reference_display_indices'], i
            assert x['reference_slots'] == y['reference_slots'], i


def encode(enc, dec, case, directory, source, label, near, env):
    stream, native, fixed = (directory / f'{label}-{s}' for s in ('stream.obu', 'native.yuv', 'fixed.yuv'))
    cmd = [enc, '--input', source, '--output', stream, '--export-recon', native, '--frames', case.frames,
           '--threads', 1, '--qp', case.qp, '--key-qp', 76, '--pred-structure', 'low-delay-p',
           '--intra-select', 'adaptive', '--partition-select', 'fixed' if case.fixed else 'adaptive',
           '--rd-mode', 'pruned', '--deterministic', '--motion-opt', 'quarter', '--entropy-adapt', 'on']
    if case.retain:
        cmd += ['--ref-period', 4]
    anchor_qp = 88 if case.qp == 98 else case.qp - 8
    if case.block:
        cmd += ['--dual-ref-period', 4, '--dual-ref-policy', 'block', '--anchor-qp', anchor_qp]
    if case.inherit:
        cmd += ['--cdf-inherit', 'on']
    if case.fine or case.fine_tail:
        cmd += ['--inter-fine', 'rd']
    if case.fine_tail:
        cmd += ['--inter-tail', 'rd']
    if near is not None:
        cmd += ['--inter-near', near]
    invoke(cmd, directory, f'encode-{label}', env)
    data = stream.read_bytes()
    wire = frame_sizes(data, (case.w, case.h, case.depth))
    assert len(wire) == case.frames
    assert [p['cdf_inherit'] for p in wire] == [False] + [case.inherit] * (case.frames - 1)
    assert [p['dpb_slots'] for p in wire] == [2 if case.block else 1] * case.frames
    for i, p in enumerate(wire):
        expected_qp = 76 if i == 0 else anchor_qp if p['refresh_mask'] & 2 else case.qp
        assert p['base_q_idx'] == expected_qp + (48 if case.depth == 10 else 0)
        if i and case.retain:
            assert p['refresh_mask'] == (i % 4 == 0)
    if case.block:
        trace = [tuple(map(int, row)) for row in PROJECTED.findall(
            (directory / f'encode-{label}.log').read_text(encoding='utf-8', errors='replace'))]
        verify_trace(trace, wire, 4)
    if case.wrap:
        assert wire[256]['order_hint'] == 0 and wire[257]['order_hint'] == 1
        assert wire[258]['reference_display_indices'] == [257, 256]
    rows = read_trace(directory / f'encode-{label}.stderr.log')
    verify_near_trace(rows, wire, case, near == 'rd')
    invoke([dec, '--codec=av2', '--rawvideo', '--summary', '--threads=1',
            f'--output-bit-depth={case.depth}', '-o', fixed, stream], directory, f'decode-{label}', env)
    length = 3 * case.w * case.h * case.frames * (2 if case.depth == 10 else 1) // (2 if case.chroma == '420' else 1)
    assert native.stat().st_size == fixed.stat().st_size == length
    digest = sha(native)
    assert sha(fixed) == digest, f'fixed decoder pixels differ for {case.name}/{label}'
    return data, wire, {
        'bytes': len(data), 'p_bytes': sum(p['bytes'] for p in wire[1:]), 'stream_sha256': sha(stream),
        'native_sha256': digest, 'fixed_recon_sha256': digest, 'raw_bytes': length,
        'trace': rows, 'totals': {k: sum(r[k] for r in rows) for k in FIELDS[1:]},
        'command': list(map(str, cmd)),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('encoder', 'baseline', 'decoder', 'out'):
        p.add_argument(f'--{name}', type=Path, required=True)
    p.add_argument('--case', action='append', choices=[c.name for c in CASES], help='run selected cases only')
    p.add_argument('--require-rank1', action='store_true', help='fail if no projected rank1 near candidate wins')
    p.add_argument('--require-odd', action='store_true', help='fail if no projected odd-Q3 near candidate wins')
    a = p.parse_args(argv)
    directory = a.out.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    dest = directory / 'result.json'
    report = {'status': 'RUNNING', 'cases': []}
    env = dict(os.environ, SVT_AV2_INTER_NEAR_TRACE='1')

    def save():
        temp = dest.with_suffix('.tmp')
        temp.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        temp.replace(dest)

    save()
    try:
        enc, baseline, dec = (x.resolve(strict=True) for x in (a.encoder, a.baseline, a.decoder))
        report.update(encoder_sha256=sha(enc), baseline_m77_sha256=sha(baseline), fixed_avm_sha256=sha(dec))
        assert report['fixed_avm_sha256'] == FIXED_SHA, 'wrong fixed AVM oracle'
        assert report['encoder_sha256'] != report['baseline_m77_sha256'], 'need independent frozen M77 executable'
        for case in CASES:
            if a.case and case.name not in a.case:
                continue
            fixture = directory / case.name
            fixture.mkdir()
            source = fixture / 'input.y4m'
            if case.phase_motion is not None:
                make_phase_motion(source, case)
            else:
                (make_clip if case.wrap else make_source)(source, case.w, case.h, case.frames, case.depth, case.chroma)
            row = {'name': case.name, 'geometry': [case.w, case.h, case.frames, case.depth, case.chroma],
                   'input_sha256': sha(source), 'status': 'RUNNING', 'points': {}}
            report['cases'].append(row)
            save()
            off, off_wire, row['points']['off'] = encode(enc, dec, case, fixture, source, 'off', 'off', env)
            old, _, row['points']['m77'] = encode(baseline, dec, case, fixture, source, 'm77', None, env)
            assert off == old and row['points']['off']['native_sha256'] == row['points']['m77']['native_sha256'], case.name
            if len(report['cases']) == 1:
                implicit, _, row['points']['default'] = encode(enc, dec, case, fixture, source, 'default', None, env)
                assert implicit == off and row['points']['default']['native_sha256'] == row['points']['off']['native_sha256']
            save()
            on, on_wire, row['points']['on'] = encode(enc, dec, case, fixture, source, 'on', 'rd', env)
            compare_wire(off_wire, on_wire)
            assert off[:off_wire[1]['offset']] == on[:on_wire[1]['offset']], f'KEY changed: {case.name}'
            summary = row['points']['on']['totals']
            if case.phase_motion is not None:
                assert summary['rank0'] > 0 and off != on, (case.name, 'no rank0 near-RD win')
                if case.block:
                    assert summary['rank1'] > 0 and summary['odd'] > 0, (case.name, 'no projected rank1 or odd-Q3 win')
            row.update(status='PASS_EXACT', unchanged_key=True, stream_changed=off != on)
            print(f'{case.name}: {summary}, stream changed={off != on}', flush=True)
            save()
        report['totals'] = {k: sum(c['points']['on']['totals'][k] for c in report['cases']) for k in FIELDS[1:]}
        report['coverage'] = {k: report['totals'][k] > 0 for k in ('trials', 'accepts', 'rank0', 'rank1', 'odd', 'empty')}
        assert report['coverage']['trials'] and report['coverage']['accepts'], 'no accepted DRL0 proposal'
        assert any(c['stream_changed'] for c in report['cases']), 'RD search never altered the stream'
        if a.require_rank1:
            assert report['coverage']['rank1'], 'no rank1 near-RD acceptance'
        if a.require_odd:
            assert report['coverage']['odd'], 'no odd-Q3 near-RD acceptance'
        report['status'] = 'PASS_NATIVE_NEAR'
    except (AssertionError, OSError, ValueError, subprocess.SubprocessError) as exc:
        report.update(status='FAIL', error=repr(exc))
        print(repr(exc), flush=True)
    save()
    return int(report['status'] != 'PASS_NATIVE_NEAR')


if __name__ == '__main__':
    raise SystemExit(main())
