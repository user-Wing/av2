"""Fixed AVM oracle for two logical references with frame-local CDF updates.

Repeated block references actually train every context. Consecutive P packets
use the same distinct frozen pictures, opposite rank maps and fresh CDFs. The
independent expected pixels are copied from preceding *decoded* references.
The negative driver omits only reference-symbol adaptation, not other updates.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess

from m4_stream import Bits, obus, sequence
from m67_two_refs_probe import FIXED, run, sha

SIDE = 512
DRIVER = r'''
#include "keyframe.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TRY(expr) do { const int st_ = (expr); if (st_) { \
    fprintf(stderr, "probe failed line %d: status=%d\n", __LINE__, st_); return 4; } } while (0)

int main(int argc, char **argv) {
    enum { SIDE = 512, SBS = 64, LEAVES = SBS * 4 };
    static int32_t coeffs[LEAVES * 3][1024];
    static SvtAv2TileCoeffBlock blocks[LEAVES * 3];
    static SvtAv2TileBlockMode modes[LEAVES];
    static uint8_t packet[262144];
    uint16_t plan[SBS];
    if (argc != 6) return 2;
    const uint32_t adaptive = (uint32_t)atoi(argv[2]);
    const uint32_t depth = (uint32_t)atoi(argv[3]);
    const uint32_t chroma = (uint32_t)atoi(argv[4]);
    const uint32_t variant = (uint32_t)atoi(argv[5]);
    if (adaptive > 1u || variant > 1u || (depth != 8u && depth != 10u) ||
        (chroma != 1u && chroma != 3u)) return 2;
    for (uint32_t j = 0; j < SBS; ++j) plan[j] = 1u;
    const uint32_t base_q_idx = depth == 10u ? 148u : 100u;
    FILE *f = NULL;
    if (fopen_s(&f, argv[1], "wb") || f == NULL) return 3;
    for (uint32_t frame = 0; frame < 6u; ++frame) {
        for (uint32_t l = 0; l < LEAVES; ++l) {
            const uint32_t c = 2u * ((l / 4u) % 8u) + (l & 1u);
            const uint32_t r = 2u * (l / 32u) + ((l >> 1u) & 1u);
            modes[l].is_inter = 1u;
            const uint32_t rank = (c >= 8u) ^ (r >= 8u);
            modes[l].reference_rank = frame >= 4u ? rank ^ variant ^ (frame & 1u) : 0u;
            for (uint32_t p = 0; p < 3u; ++p) {
                const uint32_t j = 3u*l + p;
                const uint32_t shift = p != 0u && chroma == 1u ? 1u : 0u;
                blocks[j].plane = p;
                blocks[j].x = (32u * c) >> shift;
                blocks[j].y = (32u * r) >> shift;
                blocks[j].width = blocks[j].height = 32u >> shift;
                blocks[j].qcoeff = coeffs[j];
                coeffs[j][0] = frame == 2u ? (((c + r + p) & 1u) ? -15 : 19) :
                              frame == 3u ? (((c + r + p) & 1u) ? 23 : -17) : 0;
            }
        }
        size_t n = 0;
        if (frame < 4u) {
            const uint32_t mask = frame == 2u ? 3u : frame ? 1u : 0u;
            TRY(svt_av2_encode_packet_dual_ref(SIDE,SIDE,depth,chroma,base_q_idx,frame,blocks,3u*LEAVES,
                frame ? modes : NULL,frame ? LEAVES : 0u,0u,plan,SBS,0u,frame ? 2u : 0u,frame != 0u,
                mask,0u,packet,sizeof(packet),&n));
        } else {
            TRY(svt_av2_encode_packet_two_refs_entropy(SIDE,SIDE,depth,chroma,base_q_idx,frame,blocks,
                3u*LEAVES,modes,LEAVES,0u,plan,SBS,adaptive,2u,1u,0u,packet,sizeof(packet),&n));
        }
        if (n == 0u || fwrite(packet, 1, n, f) != n) return 5;
    }
    return fclose(f) != 0;
}
'''


def assignments(invert):
    selected, visits = {}, Counter()
    for l in range(256):
        x = 2 * (l // 4 % 8) + (l & 1)
        y = 2 * (l // 32) + (l // 2 & 1)
        lft, abv = selected.get((x - 1, y)), selected.get((x, y - 1))
        ref0, ref1 = (lft, abv).count(0), (lft, abv).count(1)
        ctx = 0 if ref0 < ref1 else 1 if ref0 == ref1 else 2
        visits[ctx] += 1
        selected[x, y] = int((x >= 8) ^ (y >= 8) ^ bool(invert))
    assert all(visits[c] > 32 for c in (0, 2)) and visits[1] > 16, visits
    return selected, visits


def expected(frames, selection, depth, chroma):
    recent, long = frames[3], frames[2]
    assert recent != long
    unit = 2 if depth == 10 else 1
    out = bytearray(recent)
    offset = 0
    for p in range(3):
        sub = 2 if p and chroma == 1 else 1
        width, size = SIDE // sub, 32 // sub
        for (x, y), rank in selection.items():
            if rank:
                for row in range(y * size, (y + 1) * size):
                    start = offset + unit * (row * width + x * size)
                    end = start + unit * size
                    assert recent[start:end] != long[start:end], (p, x, y, row)
                    out[start:end] = long[start:end]
        offset += width * width * unit
    assert out != long and out != recent
    return bytes(out)


def headers(stream):
    parsed = list(obus(stream))
    assert parsed[1][0] == 1 and sequence(parsed[1][1])['slots'] == 2
    found = []
    for kind, payload, offset in parsed:
        if kind != 7:
            continue
        b = Bits(payload)
        b.expect(6, 62, 'immediate-output P')
        order = b.read(8)
        b.expect(5, 31, 'primary ref none (per-frame CDF reset)')
        mask = b.read(2)
        b.expect(1, 1, 'explicit map')
        refs = [b.read(1) for _ in range(b.read(3))]
        b.expect(7, 74, 'screen:1 integer:0 intrabc:0 quarter:1 switch:0 sharp:10')
        found.append(dict(order=order, refresh=mask, refs=refs, adaptive=1 - b.read(1), offset=offset))
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--avmdec', required=True, type=Path)
    parser.add_argument('--vcvars', type=Path, default=Path(r'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat'))
    a = parser.parse_args()
    out, build, avmdec = a.out.resolve(), a.build.resolve(strict=True), a.avmdec.resolve(strict=True)
    out.mkdir(parents=True)
    source = out / 'probe.c'
    source.write_text(DRIVER, encoding='utf-8')
    root = Path(__file__).resolve().parents[1]
    includes = [root / 'include', *[root / 'Source/Lib' / n for n in (
        'Bitstream', 'EntropyCoding', 'Common', 'Transform', 'Reconstruction', 'Prediction', 'Quantization')]]
    libs = sorted((build / 'lib').glob('svt_av2*.lib'))
    report = dict(status='RUNNING', decoder_sha256=sha(avmdec.read_bytes()), driver_sha256=sha(source.read_bytes()),
                  libraries={lib.name: sha(lib.read_bytes()) for lib in libs}, commands=[], cases=[])
    path = out / 'result.json'

    def save():
        path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')

    def compile_driver(label, extra=()):
        exe = out / f'{label}.exe'
        cmd = ['cl.exe', '/nologo', '/O2', '/MD', '/WX', '/W4', '/utf-8', '/std:c11',
               *[f'/I{p}' for p in includes], source, *extra, f'/Fe:{exe}', '/link', *libs]
        script = out / f'build-{label}.cmd'
        script.write_text(f'@call "{a.vcvars.resolve(strict=True)}"\n@if errorlevel 1 exit /b %errorlevel%\n@' +
                          subprocess.list2cmdline([str(x) for x in cmd]) + '\n@exit /b %errorlevel%\n', encoding='ascii')
        run([os.environ.get('COMSPEC', 'cmd.exe'), '/d', '/c', script], out, f'compile-{label}', out, report['commands'])
        return exe

    save()
    try:
        if report['decoder_sha256'] != FIXED:
            raise ValueError('wrong fixed decoder SHA')
        positive = compile_driver('good')
        src = (root / 'Source/Lib/EntropyCoding/motion_syntax.c').read_text(encoding='utf-8')
        marker = 'st = symbol(e, ref_cdf[ref_ctx], SVT_AV2_MODEL_SINGLE_REF + ref_ctx, rank == 0u);'
        assert src.count(marker) == 1
        bad_src = out / 'motion_frozen_ref.c'
        bad_src.write_text(src.replace(marker, 'st = svt_av2_entropy_encode_symbol(e, &ref_cdf[ref_ctx], 2u, rank == 0u);'), encoding='utf-8')
        negative = compile_driver('bad', (bad_src,))
        positives = {}
        for label, encoder, adapt, depth, chroma, variant in [
            (label, positive, adapt, depth, chroma, variant)
            for depth, chroma in ((8, 1), (10, 1), (10, 3))
            for variant in (0, 1) for label, adapt in (('static', 0), ('adaptive', 1))
        ] + [('frozen-ref-negative', negative, 1, 8, 1, 0)]:
            name = f'{label}-{depth}-{chroma}-{variant}'
            case = dict(label=label, depth=depth, chroma=chroma, variant=variant)
            report['cases'].append(case)
            group = out / name
            group.mkdir()
            obu, raw = group / 'stream.obu', group / 'output.yuv'
            try:
                run([encoder, obu, adapt, depth, chroma, variant], group, 'encode', out, report['commands'])
                stream = obu.read_bytes()
                case.update(stream_sha256=sha(stream), bytes=len(stream), headers=headers(stream))
                assert [h['refresh'] for h in case['headers']] == [1, 3, 1, 0, 0]
                assert [h['refs'] for h in case['headers']] == [[0], [0], [0], [0, 1], [0, 1]]
                assert [h['adaptive'] for h in case['headers']] == [0, 0, 0, adapt, adapt]
                case['prefix_sha256'] = sha(stream[:case['headers'][3]['offset'] - 2])
                key = (depth, chroma, variant)
                if label == 'static':
                    positives[key] = case
                elif label == 'adaptive':
                    assert case['prefix_sha256'] == positives[key]['prefix_sha256']
                    assert case['stream_sha256'] != positives[key]['stream_sha256']
                    positives[key]['adaptive_sha256'] = case['stream_sha256']
                else:
                    assert case['prefix_sha256'] == positives[key]['prefix_sha256']
                    assert case['stream_sha256'] != positives[key]['adaptive_sha256']
                try:
                    run([avmdec, '--rawvideo', '--summary', '-o', raw, obu], group, 'decode', out, report['commands'])
                except RuntimeError as exc:
                    if label != 'frozen-ref-negative':
                        raise
                    log = (group / 'decode.log').read_text(encoding='utf-8', errors='replace')
                    assert 'Failed to decode tile data' in log, log
                    case.update(status='PASS_EXPECTED_INVALID_CDF', decoder_error=str(exc))
                else:
                    decoded = raw.read_bytes()
                    case['decoded_sha256'] = sha(decoded)
                    frame_bytes = SIDE ** 2 * (6 if chroma == 3 else 3) // (1 if depth == 10 else 2)
                    assert len(decoded) == 6 * frame_bytes, f'unexpected raw display byte count {len(decoded)}'
                    frames = [decoded[i:i + frame_bytes] for i in range(0, len(decoded), frame_bytes)]
                    case['frames'] = []
                    for i in (4, 5):
                        select, visits = assignments(variant ^ (i & 1))
                        exp = expected(frames, select, depth, chroma)
                        (group / f'expected-{i}.yuv').write_bytes(exp)
                        case['frames'].append(dict(frame=i, visits=visits, expected_sha256=sha(exp),
                            fixed_sha256=sha(frames[i]), differing_bytes=sum(x != y for x, y in zip(exp, frames[i]))))
                    diff = sum(r['differing_bytes'] for r in case['frames'])
                    if label == 'frozen-ref-negative':
                        assert diff > 0, 'expected omitted training to change reconstruction'
                        case['status'] = 'PASS_EXPECTED_INVALID_CDF'
                    else:
                        assert diff == 0, f'fixed AVM differs in {diff} bytes'
                        if label == 'adaptive':
                            assert case['decoded_sha256'] == positives[key]['decoded_sha256']
                        case['status'] = 'PASS_EXACT'
            except (OSError, ValueError, RuntimeError, AssertionError, subprocess.SubprocessError) as exc:
                case.update(status='FAIL', error=str(exc))
            print(name, case['status'], case.get('error', ''), flush=True)
            save()
        report['status'] = 'PASS_FIXED_AVM_ADAPTIVE_EXACT' if all(c['status'].startswith('PASS') for c in report['cases']) else 'FAIL'
    except (OSError, ValueError, RuntimeError, AssertionError, subprocess.SubprocessError) as exc:
        report.update(status='FAIL', error=str(exc))
        print(exc, flush=True)
    save()
    return int(report['status'] == 'FAIL')


if __name__ == '__main__':
    raise SystemExit(main())
