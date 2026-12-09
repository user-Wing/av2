#!/usr/bin/env python3
"""Check adaptive P CDF inheritance against the fixed AVM decoder and M76 off."""
import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import subprocess

from m64_inter_breakdown import frame_sizes
from m69_block_ref_smoke import FIXED_SHA, TRACE as PROJECTED, make_clip, sha, verify_trace as verify_projected
from m71_projected_fine_smoke import invoke, make_source

CDF = re.compile(r'inter_cdf frame=(\d+) seed=(-?\d+) slot0=(-?\d+) slot1=(-?\d+)')


@dataclass(frozen=True)
class Case:
    name: str
    w: int
    h: int
    frames: int
    depth: int
    chroma: str = '420'
    ref_period: int = 1
    dual_policy: str = ''
    adaptive: bool = False
    wrap: bool = False
    baseline: bool = False


CASES = (
    Case('10b420-default', 152, 120, 12, 10, baseline=True),
    Case('8b420-retained', 72, 72, 12, 8, ref_period=4),
    Case('10b444-projected', 152, 120, 16, 10, '444', dual_policy='block', adaptive=True),
    Case('10b420-physical-long', 128, 64, 12, 10, dual_policy='long'),
    Case('10b420-projected-wrap', 128, 64, 260, 10, dual_policy='block', wrap=True),
)
KEY_QP, P_QP, ANCHOR_QP = 76, 104, 88


def read_cdf_trace(log):
    rows = []
    for line in log.read_text(errors='replace').splitlines():
        if not line.startswith('inter_cdf '):
            continue
        m = CDF.fullmatch(line)
        assert m is not None, f'malformed CDF trace line: {line}'
        rows.append(tuple(map(int, m.groups())))
    return rows


def check_wire(case, wire, inherit):
    assert len(wire) == case.frames, (case.name, len(wire))
    assert [p['cdf_inherit'] for p in wire] == [False] + [inherit] * (case.frames - 1), case.name
    assert {p['entropy_adaptation'] for p in wire} == {1}, case.name
    assert {p['dpb_slots'] for p in wire} == {2 if case.dual_policy else 1}, case.name
    for i, p in enumerate(wire):
        qp = KEY_QP if i == 0 else ANCHOR_QP if p['refresh_mask'] & 2 else P_QP
        assert p['base_q_idx'] == qp + (48 if case.depth == 10 else 0), (case.name, i, p)
    # AVM's coefficient CDF defaults change at qindex 90, 140 and 190. Both
    # bit depths exercise a first P across a threshold from the KEY's default.
    q_bucket = lambda q: sum(q > edge for edge in (90, 140, 190))
    assert wire[1]['reference_display_indices'] == [0]
    assert q_bucket(wire[0]['base_q_idx']) != q_bucket(wire[1]['base_q_idx'])
    if not case.dual_policy:
        assert [p['refresh_mask'] for p in wire[1:]] == [int(i % case.ref_period == 0)
                                                        for i in range(1, case.frames)]
        assert [p['reference_display_index'] for p in wire[1:]] == [((i - 1) // case.ref_period) * case.ref_period
                                                                    for i in range(1, case.frames)]
    elif case.dual_policy == 'long':
        assert all(p['reference_slots'] == [0] for p in wire[1:5])
        assert all(p['reference_slots'] == [1] for p in wire[5:])
        assert wire[5]['reference_display_indices'] == [4] and wire[6]['reference_display_indices'] == [4]
    else:
        assert {p['refresh_mask'] for p in wire[1:]} == {1, 3}, case.name
        assert {p['logical_reference_count'] for p in wire[1:]} == {1, 2}, case.name
        assert any(p['reference_slots'] == [0, 1] for p in wire[1:]), case.name
        first_seed = next(i for i, p in enumerate(wire[1:], 1) if p['refresh_mask'] == 3)
        assert wire[first_seed + 1]['logical_reference_count'] == 1, 'a refreshed alias was mapped twice'
    if case.wrap:
        assert wire[256]['order_hint'] == 0 and wire[257]['order_hint'] == 1
        assert wire[258]['reference_display_indices'] == [257, 256]


def check_trace(case, wire, rows, inherit):
    if not inherit:
        assert not rows, f'{case.name}: disabled run published CDF traces'
        return
    # Derive post-publication identities from headers, independently of the
    # encoder trace. A KEY clears deduplicated slot 1 even with a wire mask 3.
    assert len(rows) == len(wire), (case.name, f'{len(rows)} traces for {len(wire)} frames')
    slots = [0, -1]
    assert rows[0] == (0, -1, 0, -1), (case.name, rows[0])
    for i, (p, actual) in enumerate(zip(wire[1:], rows[1:], strict=True), 1):
        seed = slots[p['reference_slots'][0]]
        assert seed == p['reference_display_indices'][0], (case.name, i, seed)
        for slot in range(2):
            if p['refresh_mask'] & (1 << slot):
                slots[slot] = i
        expected = (i, seed, *slots)
        assert actual == expected, (case.name, expected, actual)


def encode(enc, dec, case, directory, source, label, option, env):
    stream, native, fixed = [directory / f'{label}-{name}' for name in ('stream.obu', 'native.yuv', 'fixed.yuv')]
    cmd = [enc, '--input', source, '--output', stream, '--export-recon', native, '--frames', case.frames,
           '--threads', 1, '--qp', P_QP, '--key-qp', KEY_QP, '--pred-structure', 'low-delay-p',
           '--intra-select', 'adaptive', '--partition-select', 'fixed' if case.wrap else 'adaptive',
           '--rd-mode', 'pruned', '--deterministic', '--motion-opt', 'quarter', '--entropy-adapt', 'on']
    if option is not None:
        cmd += ['--cdf-inherit', option]
    if case.ref_period != 1:
        cmd += ['--ref-period', case.ref_period]
    if case.dual_policy:
        cmd += ['--dual-ref-period', 4, '--dual-ref-policy', case.dual_policy, '--anchor-qp', ANCHOR_QP]
    if case.adaptive:
        cmd += ['--dual-ref-cadence', 'adaptive', '--inter-fine', 'rd', '--inter-tail', 'rd']
    invoke(cmd, directory, f'encode-{label}', env)
    data = stream.read_bytes()
    wire = frame_sizes(data, (case.w, case.h, case.depth))
    trace = read_cdf_trace(directory / f'encode-{label}.stderr.log')
    inherit = option == 'on'
    check_wire(case, wire, inherit)
    check_trace(case, wire, trace, inherit)
    proj = []
    if case.wrap:
        proj = [tuple(map(int, fields)) for fields in
                PROJECTED.findall((directory / f'encode-{label}.log').read_text(errors='replace'))]
        verify_projected(proj, wire, 4)
        assert sum(row[6] for row in proj) > 0, (case.name, label, 'no actual rank-1 inter')
    invoke([dec, '--rawvideo', '--summary', f'--output-bit-depth={case.depth}', '-o', fixed, stream],
           directory, f'decode-{label}', env)
    raw_bytes = (3 * case.w * case.h * case.frames * (2 if case.depth == 10 else 1)
                 // (2 if case.chroma == '420' else 1))
    assert native.stat().st_size == fixed.stat().st_size == raw_bytes, (case.name, label, 'raw size')
    digest = sha(native)
    assert sha(fixed) == digest, (case.name, label, 'fixed AVM pixel mismatch')
    stats = {'bytes': len(data), 'p_bytes': sum(p['bytes'] for p in wire[1:]), 'stream_sha256': sha(stream),
             'native_sha256': digest, 'fixed_recon_sha256': digest, 'raw_bytes': raw_bytes,
             'cdf_trace': trace, 'wire': wire, 'command': list(map(str, cmd))}
    if proj:
        stats['projected_rank_totals'] = [sum(row[i] for row in proj) for i in (5, 6)]
    return data, wire, stats


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('encoder', 'baseline', 'decoder', 'out'):
        parser.add_argument(f'--{key}', type=Path, required=True,
                            help='frozen M76 encoder supporting no CDF-inheritance flag' if key == 'baseline' else None)
    args = parser.parse_args(argv)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, SVT_AV2_CDF_INHERIT_TRACE='1')
    result = out / 'result.json'
    report = {'status': 'RUNNING', 'cases': []}

    def save():
        staged = result.with_suffix('.tmp')
        staged.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        staged.replace(result)

    save()
    try:
        enc, base, dec = (p.resolve(strict=True) for p in (args.encoder, args.baseline, args.decoder))
        report.update(encoder_sha256=sha(enc), baseline_m76_sha256=sha(base), fixed_avm_sha256=sha(dec))
        assert report['fixed_avm_sha256'] == FIXED_SHA, 'wrong fixed AVM decoder'
        assert report['encoder_sha256'] != report['baseline_m76_sha256'], 'expected an independent M76 executable'
        for case in CASES:
            directory = out / case.name
            directory.mkdir()
            source = directory / 'input.y4m'
            (make_clip if case.wrap else make_source)(source, case.w, case.h, case.frames, case.depth, case.chroma)
            row = {'name': case.name, 'geometry': [case.w, case.h, case.frames, case.depth, case.chroma],
                   'input_sha256': sha(source), 'status': 'RUNNING', 'points': {}}
            report['cases'].append(row)
            save()
            off, off_wire, row['points']['off'] = encode(enc, dec, case, directory, source, 'off', 'off', env)
            save()
            on, on_wire, row['points']['on'] = encode(enc, dec, case, directory, source, 'on', 'on', env)
            save()
            assert off[:off_wire[1]['offset']] == on[:on_wire[1]['offset']], (case.name, 'KEY changed')
            assert off != on, (case.name, 'stream did not change')
            # Signal consumes the same fixed-width bits. A tile payload size
            # change demonstrates an effect beyond replacing header values.
            tile_size_changes = sum(a['tile_payload_bytes'] != b['tile_payload_bytes']
                                    for a, b in zip(off_wire[1:], on_wire[1:], strict=True))
            assert tile_size_changes, (case.name, 'no P entropy payload size changed')
            if case.baseline:
                for label, executable in (('default', enc), ('m76', base)):
                    prior, _, row['points'][label] = encode(executable, dec, case, directory, source, label, None, env)
                    assert prior == off, (case.name, label, 'off stream drifted')
                    assert row['points'][label]['native_sha256'] == row['points']['off']['native_sha256'], (case.name, label)
            row.update(status='PASS_EXACT_CDF', key_identical=True, changed_p_tile_payload_sizes=tile_size_changes)
            print(f'{case.name}: P bytes {row["points"]["off"]["p_bytes"]} -> {row["points"]["on"]["p_bytes"]}; '
                  f'{tile_size_changes} changed tile sizes', flush=True)
            save()
        report['status'] = 'PASS_NATIVE_CDF_INHERIT'
    except (AssertionError, OSError, ValueError, subprocess.SubprocessError) as exc:
        report.update(status='FAIL', error=repr(exc))
        print(repr(exc), flush=True)
    save()
    return int(report['status'] != 'PASS_NATIVE_CDF_INHERIT')


if __name__ == '__main__':
    raise SystemExit(main())
