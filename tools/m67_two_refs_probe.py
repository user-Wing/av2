"""Reproduce M67's restricted two-logical-reference fixed-AVM proof on MSVC.

The Python pixel oracle splices the prior independently decoded P2/P3 planes
according to a predeclared block assignment. No encoder reconstruction, RD,
or input from an AVM encoder is used. Each invocation needs a fresh --out.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

from m4_stream import Bits, obus, sequence

FIXED = '110c7a30b2d429f1c75adb3340df149638929863eaaa241e3c3735f3e6b7c1ac'
DRIVER = r'''
#include "keyframe.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TRY(expr) do { const int st_ = (expr); if (st_) { \
    fprintf(stderr, "probe failed line %d: status=%d\n", __LINE__, st_); return 4; } } while (0)

int main(int argc, char **argv) {
    static int32_t coeffs[24][1024];
    static SvtAv2TileCoeffBlock blocks[24];
    SvtAv2TileBlockMode modes[8];
    uint8_t packet[32768];
    if (argc != 6) return 2;
    const uint32_t variant = (uint32_t)atoi(argv[2]);
    const uint32_t mixed = (uint32_t)atoi(argv[3]);
    const uint32_t depth = (uint32_t)atoi(argv[4]);
    const uint32_t chroma = (uint32_t)atoi(argv[5]);
    if (variant > 2u || mixed > 1u || (depth != 8u && depth != 10u) ||
        (chroma != 1u && chroma != 3u)) return 2;
    const uint16_t plan[2] = {(uint16_t)mixed, (uint16_t)mixed};
    const uint32_t leaves = mixed ? 8u : 2u;
    const uint32_t base_q_idx = depth == 10u ? 148u : 100u;
    FILE *f = NULL;
    if (fopen_s(&f, argv[1], "wb") || f == NULL) return 3;
    for (uint32_t i = 0; i < 5u; ++i) {
        memset(coeffs, 0, sizeof(coeffs));
        memset(modes, 0, sizeof(modes));
        for (uint32_t l = 0; l < leaves; ++l) {
            const uint32_t x = mixed ? 64u * (l / 4u) + 32u * (l & 1u) : 64u * l;
            const uint32_t y = mixed ? 32u * ((l / 2u) & 1u) : 0u;
            modes[l].is_inter = 1u;
            if (i == 4u) {
                /* Left/right and a mixed-grid variant. Another stream inverts
                 * the assignment while sharing all four prefix pictures. */
                const uint32_t rank = mixed ? (l / 2u + l / 4u) & 1u : l;
                modes[l].reference_rank = rank ^ (variant == 1u);
            }
            for (uint32_t p = 0; p < 3u; ++p) {
                const uint32_t j = 3u*l + p;
                const uint32_t shift = p && chroma == 1u ? 1u : 0u;
                blocks[j].plane = p;
                blocks[j].x = x >> shift;
                blocks[j].y = y >> shift;
                blocks[j].width = blocks[j].height = (mixed ? 32u : 64u) >> shift;
                blocks[j].qcoeff = coeffs[j];
                if (i == 2u) coeffs[j][0] = ((p + l) & 1u) ? -15 : 19;
                if (i == 3u) coeffs[j][0] = ((p + l) & 1u) ? 23 : -17;
            }
        }
        size_t n = 0u;
        if (i != 4u || variant == 2u) {
            const uint32_t mask = i == 2u ? 3u : i && i != 4u ? 1u : 0u;
            /* variant 2 is a valid one-logical-reference negative control. */
            TRY(svt_av2_encode_packet_dual_ref(128u,64u,depth,chroma,base_q_idx,i,blocks,3u*leaves,
                i ? modes : NULL,i ? leaves : 0u,0u,plan,2u,0u,i ? 2u : 0u,i != 0u,mask,0u,
                packet,sizeof(packet),&n));
        } else {
            TRY(svt_av2_encode_packet_two_refs(128u,64u,depth,chroma,base_q_idx,i,blocks,3u*leaves,
                modes,leaves,0u,plan,2u,2u,1u,0u,packet,sizeof(packet),&n));
        }
        if (!n || fwrite(packet, 1, n, f) != n) return 5;
    }
    return fclose(f) != 0;
}
'''


def sha(data):
    return hashlib.sha256(data).hexdigest()


def run(argv, out, label, cwd, records):
    cmd = [str(x) for x in argv]
    log = out / f'{label}.log'
    with log.open('xb') as f:
        status = subprocess.run(cmd, cwd=cwd, stdout=f, stderr=subprocess.STDOUT, check=False, timeout=300)
    records.append(dict(argv=cmd, exit_code=status.returncode, log=str(log)))
    if status.returncode:
        raise RuntimeError(f'{label} exited {status.returncode}; see {log}')


def parse_headers(stream):
    parsed = list(obus(stream))
    assert parsed[1][0] == 1 and sequence(parsed[1][1])['slots'] == 2
    result = []
    for k, payload, offset in parsed:
        if k != 7:
            continue
        b = Bits(payload)
        b.expect(6, 62, 'regular immediate-output P prefix')
        hint = b.read(8)
        b.expect(5, 31, 'primary reference none')
        mask = b.read(2)
        b.expect(1, 1, 'explicit reference map')
        refs = [b.read(1) for _ in range(b.read(3))]
        result.append(dict(order_hint=hint, refresh=mask, refs=refs, offset=offset))
    return result


def expected_splice(frames, mode, mixed, depth, chroma):
    long, recent = frames[2], frames[3]
    assert len(recent) == len(long) and recent != long, 'reference pictures not independently distinct'
    result = bytearray(recent)
    cursor = 0
    blocks = []
    unit = 2 if depth == 10 else 1
    side = 32 if mixed else 64
    for p in range(3):
        sub = 2 if p and chroma == 1 else 1
        w, h = 128 // sub, 64 // sub
        for l in range(8 if mixed else 2):
            x, y = (l // 4 * 64 + (l % 2) * 32, (l // 2 % 2) * 32) if mixed else (l * 64, 0)
            rank = ((l // 2 + l // 4) % 2 if mixed else l) ^ (mode == 'invert')
            if mode == 'single':
                rank = 0
            old, new = bytearray(), bytearray()
            for row in range(y // sub, (y + side) // sub):
                start = cursor + (row * w + x // sub) * unit
                end = start + side // sub * unit
                old += long[start:end]
                new += recent[start:end]
                if rank:
                    result[start:end] = long[start:end]
            if p == 0:
                assert old != new, f'fixture luma block {l} not distinguishable'
            blocks.append(dict(plane=p, block=l, rank=rank, long_sha256=sha(old), recent_sha256=sha(new),
                               expected_sha256=sha(old if rank else new)))
        cursor += w * h * unit
    return bytes(result), blocks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build', required=True, type=Path, help='existing MSVC release build with static SVT libraries')
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--avmdec', required=True, type=Path)
    p.add_argument('--vcvars', type=Path, default=Path(r'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat'))
    a = p.parse_args()
    out, build, avmdec = a.out.resolve(), a.build.resolve(strict=True), a.avmdec.resolve(strict=True)
    out.mkdir(parents=True)
    source = out / 'probe.c'; source.write_text(DRIVER, encoding='utf-8')
    decoder_sha = sha(avmdec.read_bytes())
    records = []
    report = dict(status='RUNNING', decoder=str(avmdec), decoder_sha256=decoder_sha,
                  driver_sha256=sha(source.read_bytes()), commands=records, cases=[])
    path = out / 'result.json'
    def save():
        path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    save()
    try:
        if decoder_sha != FIXED:
            raise ValueError('wrong fixed decoder SHA')
        root = Path(__file__).resolve().parents[1]
        include = [root / 'include', *[root / 'Source/Lib' / lib for lib in ('Bitstream','EntropyCoding','Common','Transform','Reconstruction','Prediction','Quantization')]]
        libs = sorted((build / 'lib').glob('svt_av2*.lib'))
        report['libraries'] = {lib.name: sha(lib.read_bytes()) for lib in libs}
        exe = out / 'probe.exe'
        buildcmd = ['cl.exe','/nologo','/O2','/MD','/WX','/W4','/utf-8','/std:c11', *[f'/I{d}' for d in include], source,
                    f'/Fe:{exe}', '/link', *libs]
        script = out / 'build-driver.cmd'
        script.write_text(f'@call "{a.vcvars.resolve(strict=True)}"\n@if errorlevel 1 exit /b %errorlevel%\n@' +
                          subprocess.list2cmdline([str(x) for x in buildcmd]) + '\n@exit /b %errorlevel%\n',
                          encoding='ascii')
        run([os.environ.get('COMSPEC', 'cmd.exe'), '/d', '/c', script], out, 'compile', out, records)
        report['exe_sha256'] = sha(exe.read_bytes())
        failed = False
        for mixed, depth, chroma in ((0,8,1),(1,8,1),(1,10,1),(1,10,3)):
            group = out / f'mixed{mixed}-depth{depth}-format{chroma}'
            group.mkdir()
            frame_size = (128 * 64 * (3 if chroma == 3 else 3/2)) * (2 if depth == 10 else 1)
            frame_size = int(frame_size)
            prefix_hash = None
            for variant, mode in enumerate(('regular','invert','single')):
                case = dict(mode=mode, mixed=mixed, bit_depth=depth, chroma=chroma)
                report['cases'].append(case)
                try:
                    s, r, exp = (group / f'{mode}.{ext}' for ext in ('obu','decoded.yuv','expected-final.yuv'))
                    run([exe,s,variant,mixed,depth,chroma], group, f'{mode}.encode', out, records)
                    data = s.read_bytes()
                    case['stream_sha256'] = sha(data)
                    case['stream_bytes'] = len(data)
                    case['headers'] = parse_headers(data)
                    assert [x['refresh'] for x in case['headers']] == [1,3,1,0]
                    assert [x['refs'] for x in case['headers']] == [[0],[0],[0],[0] if variant == 2 else [0,1]]
                    run([avmdec,'--rawvideo','--summary','-o',r,s], group, f'{mode}.decode', out, records)
                    decoded = r.read_bytes()
                    case['decoded_sha256'] = sha(decoded)
                    assert len(decoded) == 5 * frame_size, f'expected 5 decoded frames; got {len(decoded)} bytes'
                    frames = [decoded[n:n+frame_size] for n in range(0,len(decoded),frame_size)]
                    prefix = sha(b''.join(frames[:4]))
                    if prefix_hash is None:
                        prefix_hash = prefix
                    assert prefix == prefix_hash, 'assignment changed prior references'
                    case['frame_sha256s'] = [sha(frame) for frame in frames]
                    expected, blocks = expected_splice(frames, mode, mixed, depth, chroma)
                    exp.write_bytes(expected)
                    case['expected_final_sha256'] = sha(expected)
                    case['blocks'] = blocks
                    case['differing_bytes'] = sum(a != b for a,b in zip(expected,frames[4]))
                    assert expected == frames[4], 'final P differs from independently spliced references'
                    if variant != 2:
                        assert frames[4] not in frames[:4], 'dual target equals a prior whole frame'
                    case['status'] = 'PASS_EXACT'
                except (RuntimeError, OSError, ValueError, AssertionError, subprocess.SubprocessError) as exc:
                    case.update(status='FAIL', error=str(exc))
                    failed = True
                print(group.name, mode, case['status'], case.get('error',''), flush=True)
                save()
        report['status'] = 'FAIL' if failed else 'PASS_FIXED_AVM_EXACT'
    except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as exc:
        report.update(status='FAIL', error=str(exc))
        failed = True
        print(exc, flush=True)
    save()
    return int(failed)


if __name__ == '__main__':
    raise SystemExit(main())
