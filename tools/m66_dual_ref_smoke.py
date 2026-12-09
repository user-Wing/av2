"""Validate the two-physical-slot/one-logical-reference path with fixed AVM."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from m63_inter_smoke import file_sha256, generate, frame_size, run
from m64_inter_breakdown import frame_sizes
from m4_stream import obus


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('baseline', 'candidate', 'avmdec', 'out'):
        p.add_argument('--' + name, required=True, type=Path)
    a = p.parse_args()
    root = a.out.resolve()
    root.mkdir(parents=True)
    tools = {x: getattr(a, x).resolve(strict=True) for x in ('baseline', 'candidate', 'avmdec')}
    report = {'status': 'RUNNING', 'tools': {x: {'path': str(v), 'sha256': file_sha256(v)}
                                            for x, v in tools.items()}, 'cases': []}
    path = root / 'smoke.json'

    def save():
        path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')

    save()
    cases = [(16, 16, 8, '420', 258, 8), (136, 72, 8, '420', 7, 2),
             (136, 72, 10, '420', 9, 4), (136, 72, 10, '444', 9, 4)]
    failed = False
    for w, h, bd, chroma, count, period in cases:
        case_dir = root / f'{w}x{h}-{bd}-{chroma}'
        case_dir.mkdir()
        src = case_dir / 'input.y4m'
        generate(src, w, h, bd, chroma, count, quarter=True)
        rec = {'source_sha256': file_sha256(src), 'period': period, 'frames': count,
               'geometry': [w, h, bd, chroma], 'commands': [], 'modes': {}}
        report['cases'].append(rec)
        opts = ['--input', src, '--frames', count, '--threads', 1, '--pred-structure', 'low-delay-p',
                '--rd-mode', 'pruned', '--qp', 76, '--intra-select', 'adaptive', '--partition-select', 'adaptive',
                '--motion-opt', 'quarter', '--entropy-adapt', 'on' if bd == 10 else 'off']
        try:
            for mode in ('frozen', 'off', 'last', 'long', 'auto'):
                out = case_dir / mode
                out.mkdir()
                s, y, d = (out / n for n in ('stream.obu', 'internal.yuv', 'avm.yuv'))
                extra = ['--dual-ref-period', period, '--dual-ref-policy', mode] if mode in ('last', 'long', 'auto') else []
                run([tools['baseline' if mode == 'frozen' else 'candidate'], *opts, *extra,
                     '--output', s, '--export-recon', y], out / 'encode.log', rec['commands'], 300)
                run([tools['avmdec'], '--rawvideo', '--summary', '-o', d, s], out / 'decode.log', rec['commands'], 300)
                row = {'stream_sha256': file_sha256(s), 'recon_sha256': file_sha256(y), 'avm_sha256': file_sha256(d),
                       'bytes': s.stat().st_size, 'recon_bytes': y.stat().st_size}
                rec['modes'][mode] = row
                if not y.stat().st_size == d.stat().st_size == frame_size(w, h, bd, chroma) * count or row['recon_sha256'] != row['avm_sha256']:
                    raise ValueError(f'{mode}: independent decoder mismatch')
                data = s.read_bytes()
                row['key_payload_sha256'] = hashlib.sha256(next(b for k, b, _ in obus(data) if k == 4)).hexdigest()
                headers = frame_sizes(data, (w, h, bd))
                row['dpb_slots'] = headers[0]['dpb_slots']
                if len(headers) != count or row['dpb_slots'] != (2 if extra else 1):
                    raise ValueError(f'{mode}: wrong frame / DPB count')
                if mode != 'frozen':
                    anchor = rec['modes']['frozen']
                    if row['key_payload_sha256'] != anchor['key_payload_sha256']:
                        raise ValueError(f'{mode}: KEY payload changed')
                    if mode == 'off' and row['stream_sha256'] != anchor['stream_sha256']:
                        raise ValueError('dual off changed complete bitstream')
                    if mode in ('off', 'last') and row['recon_sha256'] != anchor['recon_sha256']:
                        raise ValueError(f'{mode}: reconstruction changed with LAST held fixed')
                long_picks = []
                for idx, f in enumerate(headers[1:], 1):
                    slot = f['reference_slot']; current = idx - 1
                    mask = 3 if extra and idx % period == 0 else 1
                    if f['refresh_mask'] != mask or slot and idx <= period:
                        raise ValueError(f'{mode}: wrong refresh / pre-activation slot at frame {idx}')
                    if mode == 'last' and slot or mode == 'long' and slot != (idx > period):
                        raise ValueError(f'{mode}: force mode used wrong slot at frame {idx}')
                    if slot:
                        long_picks.append(idx)
                        current -= current % period
                    if f['reference_display_index'] != current:
                        raise ValueError(f'{mode}: reference index not selected before refresh')
                row['long_frames'] = long_picks
                row['first_distinct_reference'] = next((f['display_index'] for f in headers[1:]
                    if f['reference_display_index'] != f['display_index'] - 1), None)
            if rec['modes']['long']['first_distinct_reference'] is None:
                raise ValueError('forced mode never used a distinct long reference')
            rec['status'] = 'PASS_EXACT'
        except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as e:
            rec.update(status='FAIL', error=str(e))
            failed = True
        save()
        print(case_dir.name, rec['status'], rec.get('error', ''), flush=True)
    report['status'] = 'FAIL' if failed else 'PASS_FIXED_AVM_EXACT'
    save()
    return int(failed)


if __name__ == '__main__':
    raise SystemExit(main())
