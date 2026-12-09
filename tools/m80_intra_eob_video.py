"""Separate direct P-intra EOB effects from propagation of a changed KEY.

Runs fixed AVM pixel checks and scores native M79 low-delay P prefixes.
This is an equal-Q window ablation, not a matched-quality video curve.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
from statistics import fmean
import subprocess
import sys

from m61_screen import save, sha
from m63_inter_point import read_line
from m64_inter_breakdown import frame_sizes

REPO = Path(__file__).resolve().parents[1]
EOB = re.compile(r'^intra_eob kind=(KEY|P) hint=(\d+) trials=(\d+) accepts=(\d+) '
                 r'levels=(\d+) saved_q12=(\d+)$', re.MULTILINE)


def take_prefix(source: Path, output: Path, n: int) -> tuple[int, int, str]:
    with source.open('rb') as src, output.open('xb') as dst:
        header, fields = read_line(src, 'YUV4MPEG2')
        fields = {field[0]: field[1:] for field in fields}
        w, h = int(fields['W']), int(fields['H'])
        if fields.get('C') != '420p10' or fields.get('I') != 'p':
            raise ValueError('expected native progressive C420p10 Y4M')
        dst.write(header)
        for _ in range(n):
            line, _ = read_line(src, 'FRAME')
            frame = src.read(w * h * 3)
            if len(frame) != w * h * 3:
                raise ValueError('truncated frame')
            dst.write(line)
            dst.write(frame)
    return w, h, fields['F'].replace(':', '/')


def eob_trace(log: Path, scope: str, n: int, full_sb: int) -> list[dict]:
    text = log.read_text(encoding='utf-8', errors='replace')
    values = []
    for kind, *rest in EOB.findall(text):
        hint, trials, accepts, levels, rate = map(int, rest)
        if not 0 <= accepts <= trials // 2 <= full_sb or levels < accepts or bool(rate) != bool(accepts):
            raise ValueError(f'invalid EOB counts for {kind} {hint}: {rest}')
        values.append(dict(kind=kind, hint=hint, trials=trials, accepts=accepts, levels=levels, saved_q12=rate))
    expected = []
    if scope in ('key', 'all'):
        expected.append(('KEY', 0))
    if scope in ('p', 'all'):
        expected.extend(('P', i & 255) for i in range(1, n))
    if [(r['kind'], r['hint']) for r in values] != expected:
        raise ValueError(f'incorrect frame trace coverage for {scope}: {values}')
    return values


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('input', 'encoder', 'out'):
        p.add_argument(f'--{name}', type=Path, required=True)
    p.add_argument('--frames', type=int, default=8)
    p.add_argument('--q', type=int, default=97)
    p.add_argument('--key-q', type=int, default=76)
    p.add_argument('--anchor-q', type=int, default=91)
    p.add_argument('--timeout', type=int, default=1800)
    p.add_argument('--scopes', nargs='+', choices=['off', 'signal', 'key', 'p', 'all'])
    p.add_argument('--experiment', choices=['eob', 'dct64', 'dct64+eob', 'cfl', 'ist', 'luma-compensation', 'qm12', 'ssim-rd', 'video-rect', 'fp-round', 'detail-rd', 'source-cdef'], default='eob')
    p.add_argument('--cfl-stack-dct64-p', '--stack-dct64-p', action='store_true',
                   help='also enable the M80 DCT64 projection on P in every CfL or rectangle arm')
    p.add_argument('--ibp', action='store_true', help='enable sequence IBP in every arm')
    p.add_argument('--gdf-key', action='store_true', help='apply frame-wide GDF on KEY in every arm')
    args = p.parse_args()
    if args.cfl_stack_dct64_p and args.experiment not in ('cfl', 'video-rect'):
        p.error('--stack-dct64-p requires --experiment cfl or video-rect')
    sequence_tool = args.experiment in ('cfl', 'ist')
    if args.scopes is None:
        args.scopes = ['off', 'signal', 'p'] if sequence_tool else ['off', 'p', 'key', 'all']
    if not sequence_tool and 'signal' in args.scopes:
        p.error('signal requires a sequence-level experiment')
    if not 2 <= args.frames <= 256 or len(set(args.scopes)) != len(args.scopes):
        p.error('require 2..256 frames and no duplicate scopes')
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    src = args.input.resolve(strict=True)
    encoder = args.encoder.resolve(strict=True)
    report = dict(status='RUNNING', experiment=args.experiment, ibp=args.ibp, gdf_key=args.gdf_key, q=args.q, key_q=args.key_q,
                  anchor_q=args.anchor_q, cfl_stack_dct64_p=args.cfl_stack_dct64_p,
                  input=dict(path=str(src), sha256=sha(src)),
                  encoder_sha256=sha(encoder), points={})
    dest = out / 'compare.json'
    save(dest, report)
    streams = {}
    try:
        frozen = out / 'prefix.y4m'
        w, h, fps = take_prefix(src, frozen, args.frames)
        if h not in (1080, 2160) or w != (1920 if h == 1080 else 3840):
            raise ValueError('use the frozen native 1080p or 2160p video input')
        report.update(frames=args.frames, width=w, height=h, prefix_sha256=sha(frozen))
        config = json.loads((REPO / 'tests/r13/protocol.json').read_text(encoding='utf-8'))
        tools = config['tools']
        models = config['models'][str(h)]
        for item in [tools['avmdec'], tools['scorer'], *models.values()]:
            if sha(item['path']) != item['sha256']:
                raise ValueError(f'identity mismatch for {item["path"]}')
        for scope in args.scopes:
            directory = out / scope
            cmd = [sys.executable, '-B', REPO / 'tools/m63_inter_point.py', '--mode', 'svt',
                   '--input', frozen, '--out', directory, '--encoder', encoder,
                   '--decoder', tools['avmdec']['path'], '--vmaf', tools['scorer']['path'],
                   '--v1-model', models['v1']['path'], '--neg-model', models['neg']['path'],
                   '--width', w, '--height', h, '--fps', fps, '--frames', args.frames,
                   '--motion-opt', 'quarter', '--entropy-adapt', 'on', '--dual-ref-period', 4,
                   '--dual-ref-policy', 'block', '--dual-ref-cadence', 'adaptive', '--inter-fine', 'rd',
                   '--inter-tail', 'rd', '--cdf-inherit', 'on', '--inter-near', 'rd', '--threads', 1,
                   '--q', args.q, '--key-qp', args.key_q, '--anchor-qp', args.anchor_q,
                   '--timeout', args.timeout, '--expect-input-sha256', report['prefix_sha256'],
                   '--expect-encoder-sha256', report['encoder_sha256']]
            eob_scope = scope if 'eob' in args.experiment else 'off'
            dct_scope = 'p' if args.cfl_stack_dct64_p else scope if 'dct64' in args.experiment else 'off'
            env = dict(os.environ, SVT_AV2_IBP='1' if args.ibp else '0',
                       SVT_AV2_GDF='key' if args.gdf_key else 'off',
                       SVT_AV2_INTRA_EOB=eob_scope, SVT_AV2_INTRA_EOB_TRACE='1',
                       SVT_AV2_LUMA_COMPENSATION=scope if args.experiment == 'luma-compensation' else 'off',
                       SVT_AV2_SSIM_RD=scope if args.experiment == 'ssim-rd' else 'off',
                       SVT_AV2_DETAIL_RD=scope if args.experiment == 'detail-rd' else 'off',
                       SVT_AV2_SOURCE_CDEF=scope if args.experiment == 'source-cdef' else 'off',
                       SVT_AV2_FP_ROUND=scope if args.experiment == 'fp-round' else 'off',
                       SVT_AV2_VIDEO_RECT=scope if args.experiment == 'video-rect' else 'off',
                       SVT_AV2_STILL_RECT_TRACE='1',
                       SVT_AV2_QM12=scope if args.experiment == 'qm12' else 'off',
                       SVT_AV2_DCT64_MATCH=dct_scope,
                       SVT_AV2_VIDEO_CFL=scope if args.experiment == 'cfl' else 'off',
                       SVT_AV2_VIDEO_CFL_TRACE='1',
                       SVT_AV2_INTRA_IST=scope if args.experiment == 'ist' else 'off',
                       SVT_AV2_INTRA_IST_TRACE='1')
            subprocess.run(list(map(str, cmd)), check=True, env=env)
            point = json.loads((directory / 'result.json').read_text(encoding='utf-8'))
            if point['status'] != 'PASS_FIXED_DECODE_SCORED' or not point['decoder_exact']:
                raise ValueError(f'reconstruction failure for {scope}')
            stream = (directory / 'stream.obu').read_bytes()
            wire = frame_sizes(stream, (w, h, 10), expected_ibp=args.ibp, gdf_key=args.gdf_key,
                               qm12_scope=scope if args.experiment == 'qm12' else None,
                               expected_cfl=(scope != 'off') if args.experiment == 'cfl' else None,
                               expected_ist=(scope != 'off') if args.experiment == 'ist' else None)
            if len(wire) != args.frames or sum(row['bytes'] for row in wire) != point['bytes']:
                raise ValueError(f'frame byte allocation mismatch for {scope}')
            streams[scope] = stream[:wire[1]['offset']]
            metrics = json.loads((directory / 'metrics.json').read_text(encoding='utf-8'))['frames']
            trace = eob_trace(directory / 'encode.log', eob_scope, args.frames, (w // 64) * (h // 64))
            if args.experiment == 'cfl':
                names = ('kind', 'hint', 'trials', 'accepts', 'implicit', 'saved_q12')
                pattern = r'video_cfl kind=(P|KEY) hint=(\d+) trials=(\d+) wins=(\d+) implicit=(\d+) saved_q12=(\d+)'
                rows = re.findall(pattern, (directory / 'encode.log').read_text(errors='replace'))
                trace = [dict(zip(names, (r[0], *map(int, r[1:])))) for r in rows]
                expected = (['KEY'] if scope in ('key', 'all') else []) + (['P'] * (args.frames-1) if scope in ('p', 'all') else [])
                if [row['kind'] for row in trace] != expected:
                    raise ValueError(f'CfL activation mismatch for {scope}')
            if args.experiment == 'video-rect':
                log = (directory / 'encode.log').read_text(errors='replace')
                trace = [dict(kind=k, hint=int(h), trials=int(t), accepts=int(wins)) for k, h, t, wins in
                         re.findall(r'video_rect kind=(P|KEY) hint=(\d+) trials=(\d+) wins=(\d+)', log)]
                expected = ([('KEY', 0)] if scope in ('key', 'all') else []) + (
                    [('P', i) for i in range(1, args.frames)] if scope in ('p', 'all') else [])
                if [(row['kind'], row['hint']) for row in trace] != expected:
                    raise ValueError(f'video rectangle activation mismatch for {scope}')
            if args.experiment == 'ist':
                log = (directory / 'encode.log').read_text(errors='replace')
                rows = re.findall(r'intra_ist kind=(P|KEY) hint=(\d+) trials=(\d+) wins=(\d+)', log)
                trace = [dict(kind=kind, hint=int(hint), trials=int(trials), accepts=int(wins))
                         for kind, hint, trials, wins in rows]
                expected = ([('KEY', 0)] if scope in ('key', 'all') else []) + (
                    [('P', i) for i in range(1, args.frames)] if scope in ('p', 'all') else [])
                if [(row['kind'], row['hint']) for row in trace] != expected:
                    raise ValueError(f'IST activation mismatch for {scope}')
            report['points'][scope] = dict(bytes=point['bytes'], key_bytes=wire[0]['bytes'],
                p_bytes=sum(row['bytes'] for row in wire[1:]), v1=point['v1'], neg=point['neg'],
                p_v1=fmean(row['metrics']['v1'] for row in metrics[1:]),
                p_neg=fmean(row['metrics']['neg'] for row in metrics[1:]),
                p_accepts=sum(row['accepts'] for row in trace if row['kind'] == 'P'),
                trace=trace, stream_sha256=point['stream_sha256'], recon_sha256=point['decoded_sha256'])
            save(dest, report)
        report['identical_key_ablation'] = {}
        for base, candidate in [('signal' if sequence_tool else 'off', 'p'), ('key', 'all')]:
            if not {base, candidate} <= streams.keys():
                continue
            if streams[base] != streams[candidate]:
                raise ValueError(f'identical-key attribution broken for {base} vs {candidate}')
            x, y = report['points'][base], report['points'][candidate]
            report['identical_key_ablation'][f'{base}_vs_{candidate}'] = dict(
                key_obu_exact=True, p_byte_delta=y['p_bytes'] - x['p_bytes'],
                p_v1_delta=y['p_v1'] - x['p_v1'], p_neg_delta=y['p_neg'] - x['p_neg'])
        report['status'] = 'PASS_FIXED_DECODE_DIAGNOSTIC'
    except (OSError, KeyError, ValueError, subprocess.SubprocessError) as exc:
        report.update(status='FAILED', error=repr(exc))
    save(dest, report)
    return int(report['status'] != 'PASS_FIXED_DECODE_DIAGNOSTIC')


if __name__ == '__main__':
    raise SystemExit(main())
