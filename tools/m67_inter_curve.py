"""Audit consistent completed inter points before comparing V1 and NEG curves."""
import argparse
import json
import math
from pathlib import Path
import sys

from m63_inter_point import AVMDEC_SHA, file_sha

BAND = (93.0, 97.0)
PASS = 'PASS_FIXED_DECODE_SCORED'


def parameter_signature(row):
    """Discard exactly the output filename and the single declared quality knob."""
    enc = [stage['command'] for stage in row['commands'] if stage['stage'] == 'encode']
    if len(enc) != 1:
        raise ValueError('expected one encode command')
    command = enc[0][1:]  # executable identity is hashed separately
    signature = []
    if row['mode'] == 'svt':
        marker, outputs = '--qp', ('--output', '--export-recon')
        if command.count(marker) != 1 or command[command.index(marker) + 1] != str(row['q']):
            raise ValueError('SVT nominal Q does not match the encode command')
        outputs = outputs + (marker,)
    else:
        cq = [s for s in command if s.startswith('--cq-level=')]
        if cq != [f"--cq-level={row['q']}"] or '--cpu-used=0' not in command:
            raise ValueError('anchor must be AOM p0 with recorded CQ')
        outputs = ('-o',)
    i = 0
    while i < len(command):
        token = command[i]
        if token in outputs:
            if i + 1 == len(command):
                raise ValueError(f'missing value for {token}')
            i += 2
        elif token.startswith('--cq-level=') and row['mode'] != 'svt':
            i += 1
        else:
            signature.append(token)
            i += 1
    return signature


def verify(path, allowed_modes):
    with path.open(encoding='utf-8') as f:
        row = json.load(f)
    if row['status'] != PASS or row['mode'] not in allowed_modes:
        raise ValueError(f'not a completed point in {allowed_modes}: {path}')
    if row['mode'] == 'svt' and (row.get('decoder_exact') is not True or
            row['tools']['decoder']['sha256'] != AVMDEC_SHA or row['internal_sha256'] != row['decoded_sha256']):
        raise ValueError(f'point lacks exact fixed-AVM proof: {path}')
    actual = path.parent / 'stream.obu'
    if actual.stat().st_size != row['bytes'] or row['bytes'] < 1 or file_sha(actual) != row['stream_sha256']:
        raise ValueError(f'actual stream differs from recorded bytes/SHA: {path}')
    s = row['source']
    if s['sha256'] != row['input_sha256'] or any(s[k] != row[k] for k in ('frames', 'width', 'height')) or (
        row['decoded_bytes'] != row['decoded_bytes_expected'] or row['decoded_bytes'] != row['frames'] * s['frame_bytes']
    ):
        raise ValueError(f'actual display geometry/frame count inconsistency: {path}')
    if any(not math.isfinite(row[m]) or not 0 <= row[m] <= 100 for m in ('v1', 'neg')):
        raise ValueError(f'invalid quality score: {path}')
    sample = {k: s[k] for k in ('sha256', 'reference_sha256', 'frames', 'width', 'height', 'fps', 'bit_depth', 'pixel_format')}
    sample['quality_models'] = {m: row['models'][m]['sha256'] for m in ('v1', 'neg')}
    sample['scorer_sha256'] = row['tools']['vmaf']['sha256']
    config = {'mode': row['mode'], 'threads': row['threads'], 'argv_except_output_and_q': parameter_signature(row),
              'encoder_sha256': row['tools']['encoder']['sha256'], 'decoder_sha256': row['tools']['decoder']['sha256']}
    point = {k: row[k] for k in ('q', 'bytes', 'v1', 'neg', 'stream_sha256', 'decoded_sha256')}
    point['manifest'] = str(path.resolve())
    return sample, config, point


def load(paths, allowed_modes):
    combined = [verify(path, allowed_modes) for path in paths]
    src, cfg, _ = combined[0]
    if any((s, c) != (src, cfg) for s, c, _ in combined):
        raise ValueError('mixed input, quality models, toolchain or encode policy within a curve')
    points = sorted((p for _, _, p in combined), key=lambda p: p['bytes'])
    if any(len({p[k] for p in points}) != len(points) for k in ('q', 'bytes', 'stream_sha256')):
        raise ValueError('repeated Q, byte size or stream within one curve')
    return src, cfg, points


def coverage(points):
    qs = [p['v1'] for p in points]
    interior = len({q for q in qs if BAND[0] < q < BAND[1]})
    below, above = min(qs) < BAND[0], max(qs) > BAND[1]
    return {'interior_points': interior, 'below_low': below, 'above_high': above,
            'eligible': interior >= 5 and below and above, 'v1_rises_with_bytes': all(a < b for a, b in zip(qs, qs[1:]))}


def formal_aom_profile(cfg, frames):
    """Recognize the pinned whole-clip low-delay AOM p0 recipe, not its label."""
    if cfg['mode'] != 'aom-ld' or cfg['threads'] != 1:
        return False
    tokens = cfg['argv_except_output_and_q'][:-1]  # final token is the input
    required = {
        '--cpu-used': '0', '--threads': '1', '--row-mt': '0', '--lag-in-frames': '0',
        '--auto-alt-ref': '0', '--enable-fwd-kf': '0', '--passes': '1', '--end-usage': 'q',
        '--tile-columns': '0', '--tile-rows': '0', '--bit-depth': '10', '--input-bit-depth': '10',
        '--kf-min-dist': str(frames), '--kf-max-dist': str(frames), '--limit': str(frames),
    }
    return all([token for token in tokens if token == k or token.startswith(k + '=')] == [k + '=' + v]
               for k, v in required.items()) and tokens.count('--obu') == 1 and tokens.count('--good') == 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--svt', type=Path, nargs='+', required=True)
    parser.add_argument('--aom', type=Path, nargs='+', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--formal-aom', action='store_true', help='require the whole-clip 1T row0 AOM p0 profile')
    a = parser.parse_args(argv)
    try:
        src, svt_cfg, svt = load(a.svt, ('svt',))
        other, aom_cfg, aom = load(a.aom, ('aom', 'aom-ld'))
        if src != other:
            raise ValueError('AOM and SVT use different input/display/model/scorer identities')
        formal_aom = formal_aom_profile(aom_cfg, src['frames'])
        if a.formal_aom and not formal_aom:
            raise ValueError('AOM argv does not match the formal whole-clip p0 LD 1T row0 anchor')
        sa, aa = coverage(svt), coverage(aom)
        connected = [max(min(r['v1'] for r in svt), min(r['v1'] for r in aom)),
                     min(max(r['v1'] for r in svt), max(r['v1'] for r in aom))]
        report = {'status': 'INSUFFICIENT_BRACKETED_POINTS', 'band': BAND, 'sample': src,
                  'formal_aom_whole_clip_1t_row0': formal_aom,
                   'measured_common_v1': connected if connected[0] <= connected[1] else None,
                  'svt': {'config': svt_cfg, 'coverage': sa, 'points': svt},
                  'aom': {'config': aom_cfg, 'coverage': aa, 'points': aom}}
        if sa['eligible'] and aa['eligible']:
            if not aa['v1_rises_with_bytes']:
                raise ValueError('AOM reference V1 must strictly increase with bytes; retain and investigate inversions')
            import joint_quality as jq
            report['status'] = 'CURVES_EVALUATED_NO_EXTRAPOLATION'
            report['comparisons'] = {}
            for method in ('pchip', 'linear'):
                for constraints in (('v1',), ('v1', 'neg')):
                    comparison = jq.compare_joint(svt, aom, method, band=BAND, constraints=constraints)
                    report['comparisons'][f"{method}/{'_'.join(constraints)}"] = comparison
        a.out.parent.mkdir(parents=True, exist_ok=True)
        with a.out.open('x', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False, allow_nan=False)
            f.write('\n')
        print(report['status'], f"SVT interiors={sa['interior_points']}; AOM interiors={aa['interior_points']}")
        return 0
    except (OSError, ValueError, TypeError, KeyError, ImportError) as exc:
        print(f'curve rejected: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
