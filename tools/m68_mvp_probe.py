"""Fixed AVM differential proof of bounded cross-reference MVP arithmetic.

Run using the frozen M67 task18 archives and generated motion override, never
with a modified production tree. Only this artifact can accept eighth-luma
mode metadata. The pixel oracle is a separate scalar Q7 filter over the two
advertised raw prefix pictures, not an encoder recon dump or another variant.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess

from m67_two_refs_probe import DRIVER, FIXED, parse_headers, run, sha

VCVARS = Path(r'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat')
M67 = Path('artifacts/task-18-two-ref-probe')
HEADER = Path('Source/Lib/EntropyCoding/motion_two_ref_mvp.h')
UNIT = Path('tests/unit/test_motion_two_ref_mvp.c')

ADV = r'''
#include "motion_two_ref_mvp.h"
uint32_t proof_distance[2];
uint32_t proof_width, proof_height;
int main(int argc, char **argv) {
    static int32_t coeffs[48][1024];
    static SvtAv2TileCoeffBlock blocks[48];
    SvtAv2TileBlockMode modes[16];
    SvtAv2TileBlockMode final_modes[16];
    uint16_t plan[4];
    uint32_t x[16], y[16], side[16], leaf_count = 0;
    uint32_t cols, rows, last, ds0, ds1, depth, format;
    uint8_t packet[65536];
    if (argc != 3) return 2;
    FILE *a = NULL, *f = NULL;
    if (fopen_s(&a, argv[1], "r") || a == NULL) return 2;
    if (fscanf_s(a, "%u%u%u%u%u%u%u", &cols, &rows, &last, &ds0, &ds1, &depth, &format) != 7 ||
        !cols || !rows || cols * rows > 4 || ds0 >= ds1 || ds1 >= last ||
        (depth != 8u && depth != 10u) || (format != 1u && format != 3u) || (format == 3u && depth != 10u) ||
        !svt_av2_mvp_two_past_distances(last, last - ds0, last - ds1, proof_distance)) return 2;
    proof_width = cols * 64u;
    proof_height = rows * 64u;
    for (uint32_t i = 0; i < cols * rows; ++i) {
        uint32_t split;
        if (fscanf_s(a, "%u", &split) != 1 || split > 1u) return 2;
        plan[i] = (uint16_t)split;
        for (uint32_t q = 0; q < (split ? 4u : 1u); ++q) {
            const uint32_t k = leaf_count++;
            side[k] = split ? 32u : 64u;
            x[k] = 64u * (i % cols) + 32u * (q & 1u);
            y[k] = 64u * (i / cols) + 32u * (q >> 1u);
        }
    }
    for (uint32_t l = 0; l < leaf_count; ++l) {
        SvtAv2TileBlockMode *m = &final_modes[l];
        m->is_inter = 1;
        if (fscanf_s(a, "%u%d%d", &m->reference_rank, &m->mv_x, &m->mv_y) != 3 ||
            m->reference_rank > 1u) return 2;
    }
    if (fclose(a) || fopen_s(&f, argv[2], "wb") || f == NULL) return 3;
    for (uint32_t i = 0; i <= last; ++i) {
        memset(coeffs, 0, sizeof(coeffs));
        memset(modes, 0, sizeof(modes));
        const int slot1_update = i == last - ds1;
        const int slot0_update = i == last - ds0;
        for (uint32_t l = 0; l < leaf_count; ++l) {
            modes[l].is_inter = 1u;
            if (i == last) modes[l] = final_modes[l];
            for (uint32_t p = 0; p < 3u; ++p) {
                const uint32_t j = 3u*l + p, shift = p != 0u && format == 1u;
                blocks[j].plane = p;
                blocks[j].x = x[l] >> shift;
                blocks[j].y = y[l] >> shift;
                blocks[j].width = blocks[j].height = side[l] >> shift;
                blocks[j].qcoeff = coeffs[j];
                const int32_t polarity = (p + l) & 1u ? -1 : 1;
                if (slot1_update || slot0_update) {
                    /* Two textured, independent prefix reconstructions. */
                    const uint32_t step = blocks[j].width > 32u ? 32u : blocks[j].width;
                    coeffs[j][0] = polarity * (slot1_update ? 14 : -19);
                    coeffs[j][1] = polarity * (slot1_update ? -23 : 21);
                    coeffs[j][step] = polarity * (slot1_update ? 31 : -28);
                    coeffs[j][2u * step + 2u] = polarity * (slot1_update ? 9 : -10);
                    coeffs[j][7u * step] = polarity * (slot1_update ? 59 : -63);
                }
            }
        }
        size_t n = 0u;
        if (i != last) {
            const uint32_t mask = slot1_update ? 3u : i && i <= last - ds0 ? 1u : 0u;
            TRY(svt_av2_encode_packet_dual_ref(proof_width,proof_height,depth,format,100u+(depth==10u ? 48u : 0u),i,blocks,3u*leaf_count,
                i ? modes : NULL,i ? leaf_count : 0u,0u,plan,cols*rows,0u,i ? 2u : 0u,i != 0u,mask,0u,
                packet,sizeof(packet),&n));
        } else {
            TRY(svt_av2_encode_packet_two_refs(proof_width,proof_height,depth,format,100u+(depth==10u ? 48u : 0u),i,blocks,3u*leaf_count,
                modes,leaf_count,0u,plan,cols*rows,2u,1u,0u,packet,sizeof(packet),&n));
        }
        if (!n || fwrite(packet, 1, n, f) != n) return 5;
    }
    return fclose(f) != 0;
}
'''

# For each adversarial model, intentionally operate outside exact parity when
# needed, pretending it can code the target. The fixed decoder then reveals
# accepted-but-wrong pixels, not just failures of our own new range checks.
BACKENDS = {'normative': 0, 'truncate': 1, 'first-any': 2, 'exact-rational': 3,
            'quantize-to-quarter': 4}

OVERRIDE_SELECT = r'''
    int32_t px = 0, py = 0;
    const SvtAv2MotionCell* chosen = NULL;
    int derived = 0;
    for (uint32_t i = 0; i < 9u; ++i) {
        const SvtAv2MotionCell* c = candidates[i];
        if (!c || !c->is_inter) continue;
        if (!s->two_refs || c->is_inter == reference_plus_one) {
            chosen = c; derived = 0; break;
        }
        if (!chosen) { chosen = c; derived = 1; }
        if (proof_variant == 2) break;
    }
    if (chosen) { px = chosen->mv_x; py = chosen->mv_y; }
    if (m->is_inter && s->two_refs && derived) {
        const uint32_t a = proof_distance[rank], d = proof_distance[chosen->is_inter - 1u];
        switch (proof_variant) {
        case 1:
            px = px * (int32_t)a / (int32_t)d;
            py = py * (int32_t)a / (int32_t)d;
            break;
        case 3:
            px = proof_exact_rational(px, a, d);
            py = proof_exact_rational(py, a, d);
            break;
        default:
            if (!svt_av2_mvp_project_q3(px, a, d, &px) || !svt_av2_mvp_project_q3(py, a, d, &py))
                return SVT_AV2_ENTROPY_ERROR_RANGE;
            if (proof_variant == 4) {
                px = px < 0 ? -(((-px + 1) / 2) * 2) : ((px + 1) / 2) * 2;
                py = py < 0 ? -(((-py + 1) / 2) * 2) : ((py + 1) / 2) * 2;
            }
        }
    }
    int32_t dx = m->mv_x - px, dy = m->mv_y - py;
    if (m->is_inter && s->two_refs) {
        /* Only nominal full 64/32 leaves in these fixtures. */
        px = proof_clip(px, b->x, b->w, proof_width);
        py = proof_clip(py, b->y, b->h, proof_height);
        if (proof_variant == 0) {
            if (!svt_av2_mvp_quarter_delta(m->mv_x, px, &dx) ||
                !svt_av2_mvp_quarter_delta(m->mv_y, py, &dy)) {
                fprintf(stderr, "not representable x=%u y=%u q3=%d,%d pred=%d,%d\n",
                    b->x, b->y, m->mv_x, m->mv_y, px, py);
                return SVT_AV2_ENTROPY_ERROR_RANGE;
            }
        } else {
            dx = (m->mv_x - px) / 2; dy = (m->mv_y - py) / 2;
        }
    }
    const uint32_t is_new = m->is_inter && (dx || dy);
'''

PRELUDE = r'''
#include "motion_two_ref_mvp.h"
#include <stdio.h>
extern uint32_t proof_distance[2], proof_width, proof_height;
static int32_t proof_exact_rational(int32_t v, uint32_t n, uint32_t d) {
    const uint32_t a = (uint32_t)(v < 0 ? -v : v);
    const int32_t r = (int32_t)((2u * a * n + d) / (2u * d));
    return v < 0 ? -r : r;
}
static int32_t proof_clip(int32_t v, uint32_t start, uint32_t span, uint32_t dimension) {
    const int32_t lo = -8 * (int32_t)(start + span + 16u);
    const int32_t hi = 8 * (int32_t)(dimension - start + 16u);
    return v < lo ? lo : v > hi ? hi : v;
}
'''


def substitute_motion(snapshot, variant):
    begin, end = '    /* Projection-unevaluated gate:', '    const uint8_t reference_plus_one'
    a, b = snapshot.index(begin), snapshot.index(end)
    assert a < b and 'm->mv_y != 0' in snapshot[a:b]
    motion = snapshot[:a] + '''    if (s->two_refs && (rank > m->is_inter || s->mv_half != 2u ||
        (b->w != 32u && b->w != 64u) || (b->h != 32u && b->h != 64u) || e->models != NULL))
        return SVT_AV2_ENTROPY_ERROR_RANGE;
''' + snapshot[b:]
    motion = motion.replace('const int32_t limit = s->mv_half', 'const int32_t limit = s->two_refs ? 128 : s->mv_half', 1)
    a, b = motion.index('    int32_t px = 0, py = 0;'), motion.index('    uint32_t skip_ctx = 0;')
    assert a < b and 'Fixture known P4' in motion[a:b]
    motion = motion[:a] + OVERRIDE_SELECT + motion[b:]
    old = 'motion_write_difference(e, m->mv_x-px, m->mv_y-py, s->mv_half)'
    assert motion.count(old) == 1
    motion = motion.replace(old, 'motion_write_difference(e, dx, dy, s->mv_half)')
    return f'static int proof_variant = {variant};\n' + PRELUDE + motion


# Q7 SHARP, normative order 0..15. Nonzero eighth-luma phases sample
# even rows on Y and can sample odd rows on 420 chroma. Span >=16 for
# these fixtures so the small-filter variant does not apply.
SHARP = (
    (0,0,0,128,0,0,0,0), (-2,2,-6,126,8,-2,2,0),
    (-2,6,-12,124,16,-6,4,-2), (-2,8,-18,120,26,-10,6,-2),
    (-4,10,-22,116,38,-14,6,-2), (-4,10,-22,108,48,-18,8,-2),
    (-4,10,-24,100,60,-20,8,-2), (-4,10,-24,90,70,-22,10,-2),
    (-4,12,-24,80,80,-24,12,-4), (-2,10,-22,70,90,-24,10,-4),
    (-2,8,-20,60,100,-24,10,-4), (-2,8,-18,48,108,-22,10,-4),
    (-2,6,-14,38,116,-22,10,-4), (-2,6,-10,26,120,-18,8,-2),
    (-2,4,-6,16,124,-12,6,-2), (0,2,-2,8,126,-6,2,-2),
)


def leaves(cols, plan):
    for n, split in enumerate(plan):
        for j in range(4 if split else 1):
            yield 64*(n % cols)+32*(j % 2), 64*(n // cols)+32*(j // 2), 32 if split else 64


def predict_prefix(refs, cols, rows, plan, motions, depth=8, chroma=1):
    from array import array
    from sys import byteorder
    if depth == 10:
        refs = [array('H', s) for s in refs]
        if byteorder != 'little':
            for src in refs:
                src.byteswap()
        result = array('H', [0]) * len(refs[0])
    else:
        result = bytearray(len(refs[0]))
    offset = 0
    for p in range(3):
        step = 2 if p and chroma == 1 else 1
        width, height = 64 * cols // step, 64 * rows // step
        for (x, y, span), (rank, dx, dy) in zip(leaves(cols, plan), motions, strict=True):
            x, y, span = x // step, y // step, span // step
            dx, fx = divmod(dx * (2 // step), 16)
            dy, fy = divmod(dy * (2 // step), 16)
            tx = [(i-3, a) for i, a in enumerate(SHARP[fx]) if a]
            ty = [(i-3, a) for i, a in enumerate(SHARP[fy]) if a]
            source = refs[rank]
            # Clip each reference tap to the visible edge. Keep signed Python
            # arithmetic and round each separable pass at its normative stage.
            refx = [[(min(width-1, max(0, xx+dx+j)), a) for j, a in tx]
                    for xx in range(x, x+span)]
            horizontal = [[(sum(source[offset + row*width + col]*a for col, a in taps)+4)//8
                           for taps in refx] for row in range(height)]
            for yy in range(y,y+span):
                taps = [(min(height-1,max(0,yy+dy+j)), a) for j, a in ty]
                for i in range(span):
                    val = (sum(horizontal[row][i]*a for row,a in taps)+1024)//2048
                    result[offset+yy*width+x+i] = min((1 << depth) - 1,max(0,val))
        offset += width * height
    if depth == 10 and byteorder != 'little':
        result.byteswap()
    return bytes(result)


def probes():
    # Cases name, grid, last absolute display index, distances, partition
    # plan, each leaf (rank,x,y) in eighth-luma units, required bad variants.
    for sign in (1, -1):
        for axis in (0, 1):
            v = lambda a: [a*sign, 0] if axis == 0 else [0, a*sign]
            yield ('odd-'+('x' if axis == 0 else 'y')+('-pos' if sign == 1 else '-neg'),
                   2, 1, 9, (2,3), [0,0], [(1,*v(4)),(0,*v(1))], ('truncate',))
        yield ('signed-half-tie-'+('pos' if sign == 1 else 'neg'),
               3, 1, 9, (2,3), [0,0,0], [(1,2*sign,0),(0,1*sign,0),(1,0,0)],
               ('truncate',))
    for sign in (1,-1):
        # The first rank1 site is one entire 64px SB away from final rank1.
        # Ranks 1->0->1 make an odd MV a subsequent projector input.
        yield ('truncated-reciprocal-'+('pos' if sign == 1 else 'neg'),
               3, 1, 10, (6,7), [0,0,0], [(1,4*sign,0),(0,3*sign,0),(1,5*sign,0)],
               ('exact-rational', 'quantize-to-quarter'))
    yield ('mixed-direct-before-derived', 2, 1, 9, (1,3), [1,0],
           [(0,4,-8),(1,16,-24),(0,8,-8),(1,18,-24),(1,18,-24)], ('first-any',))
    yield ('sb-row-competing-derived', 1, 2, 9, (1,3), [1,1],
           [(0,4,0),(0,6,0),(0,4,0),(0,6,0), (0,8,0),(1,26,0),(0,8,0),(1,26,0)], ('first-any',))
    yield ('wrap-257', 2, 1, 257, (1,3), [0,0],
           [(1,-8,10),(0,-1,5)], ('truncate',))


def first_difference(expected, actual, width, height, depth=8, chroma=1):
    step = 1 if depth == 8 else 2
    for offset in range(0, len(expected), step):
        a = int.from_bytes(expected[offset:offset+step], 'little')
        b = int.from_bytes(actual[offset:offset+step], 'little')
        if a == b:
            continue
        i = offset // step
        for p in range(3):
            w,h = (width,height) if p == 0 or chroma == 3 else (width//2,height//2)
            if i < w*h:
                return dict(plane=p, x=i%w, y=i//w, expected=a, decoded=b)
            i -= w*h


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--worktree', default=Path.cwd(), type=Path)
    p.add_argument('--build', default=M67 / 'build', type=Path, help='frozen M67 or current integrated build')
    p.add_argument('--integrated', action='store_true', help='link actual archive motion writer, no override')
    p.add_argument('--snapshot', default=M67 / 'projection-first/project-ratio/artifact-only-motion.c', type=Path)
    p.add_argument('--avmdec', required=True, type=Path)
    p.add_argument('--vcvars', default=VCVARS, type=Path)
    args = p.parse_args()
    root, out, avm = args.worktree.resolve(strict=True), args.out.resolve(), args.avmdec.resolve(strict=True)
    out.mkdir(parents=True)
    report = dict(status='RUNNING', commands=[], scenarios=[])
    manifest = out/'result.json'

    def save():
        manifest.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')

    def record(cmd, directory, label):
        run(cmd, directory, label, directory, report['commands'])

    def cl(directory, label, options):
        batch = directory/(label+'.cmd')
        batch.write_text(f'@call "{args.vcvars}"\n@if errorlevel 1 exit /b %errorlevel%\n@' +
                         subprocess.list2cmdline([str(x) for x in ['cl.exe','/nologo','/O2','/MD','/WX','/W4',
                                                                         '/utf-8','/std:c11',*options]]) +
                         '\n@exit /b %errorlevel%\n', encoding='ascii')
        record([os.environ.get('COMSPEC','cmd.exe'),'/d','/c',batch], directory, label)

    save()
    try:
        assert sha(avm.read_bytes()) == FIXED, 'wrong fixed decoder'
        report['decoder_sha256'] = FIXED
        snapshot = args.snapshot.resolve(strict=True).read_text(encoding='utf-8')
        report['snapshot_sha256'] = sha(snapshot.encode())
        report['projection_helper_sha256'] = sha((root/HEADER).read_bytes())
        libs = sorted((args.build.resolve(strict=True)/'lib').glob('svt_av2*.lib'))
        assert libs
        report['archives'] = {str(f):sha(f.read_bytes()) for f in libs}
        # Freeze old public/internal declarations used by the archive build
        # into the evidence so concurrent branches do not change the already
        # recorded proof. Mode ABI and static layout are still the M67 ones.
        includes = out/'frozen-include'
        includes.mkdir()
        for file in ('Source/Lib/Bitstream/keyframe.h','Source/Lib/EntropyCoding/motion_syntax.h'):
            frozen = root / 'artifacts/task-21-mvp/probe-03/frozen-include' / Path(file).name
            src = root / file if args.integrated or not frozen.exists() else frozen
            (includes/Path(file).name).write_bytes(src.read_bytes())
        driver = out/'driver.c'
        adv = ADV
        if args.integrated:
            adv = adv.replace('svt_av2_encode_packet_two_refs(', 'svt_av2_encode_packet_two_refs_projected(')
            adv = adv.replace('plan,cols*rows,2u,1u,0u,packet',
                              'plan,cols*rows,1u,2u,1u,0u,proof_distance,packet')
            if 'proof_distance,packet' not in adv:
                raise ValueError('projected driver replacement did not take')
        driver.write_text(DRIVER.split('int main(')[0] + adv, encoding='utf-8')
        dirs = [includes, root/'include', *[root/'Source/Lib'/x for x in
                ('Bitstream','EntropyCoding','Common','Transform','Prediction','Quantization','Reconstruction')]]
        ip = [f'/I{path}' for path in dirs]
        unit = out/'unit.exe'
        cl(out,'unit-compile',[*ip,root/UNIT,f'/Fe:{unit}'])
        record([unit],out,'unit-run')
        executables = {}
        if args.integrated:
            exe = out/'probe.exe'
            cl(out, 'compile', [*ip,driver,f'/Fe:{exe}','/link',*libs])
            executables['normative'] = exe
        else:
            for name, variant in BACKENDS.items():
                d = out/name
                d.mkdir()
                src = d/'artifact-only-motion.c'
                src.write_text(substitute_motion(snapshot,variant),encoding='utf-8')
                exe = d/'probe.exe'
                cl(d,'compile',[*ip,driver,src,f'/Fe:{exe}','/link',*libs])
                executables[name] = exe
        formats = ((8,1), (10,1), (10,3)) if args.integrated else ((8,1),)
        cases = ((case,depth,chroma) for depth,chroma in formats for case in probes())
        for (name,cols,rows,last,ds,plan,mvs,required_bad),depth,chroma in cases:
            d = out/(name if depth == 8 else f'{name}-{depth}b-{chroma}')
            d.mkdir()
            design = d/'fixture.txt'
            assert len(mvs) == sum(4 if split else 1 for split in plan)
            design.write_text(f'{cols} {rows} {last} {ds[0]} {ds[1]} {depth} {chroma}\n'+' '.join(map(str,plan))+'\n'+
                              '\n'.join(' '.join(map(str,m)) for m in mvs)+'\n',encoding='ascii')
            refs = [last-dist for dist in ds]
            width,height = 64*cols,64*rows
            entry = dict(scenario=name, width=width, height=height, bit_depth=depth, chroma=chroma,
                         current=last, refs=refs, distances=ds, leaves=list(leaves(cols,plan)), rank_motion_q3=mvs,
                         required_bad=required_bad, variants={})
            report['scenarios'].append(entry)
            expected, prefix = None, None
            n = width*height*3//(2 if chroma == 1 else 1)*(1 if depth == 8 else 2)
            for variant,exe in executables.items():
                result = entry['variants'][variant] = dict(status='RUNNING')
                obu, yuv = d/(variant+'.obu'), d/(variant+'.decoded.yuv')
                try:
                    record([exe,design,obu],d,variant+'.enc')
                    stream = obu.read_bytes()
                    headers = parse_headers(stream)
                    assert len(headers) == last and headers[-1]['refs'] == [0,1]
                    assert all(header['order_hint'] == (i & 255) for i,header in enumerate(headers,1))
                    slots = [0,None]
                    for i,header in enumerate(headers[:-1],1):
                        for slot in (0,1):
                            if header['refresh'] & (1<<slot):
                                slots[slot] = i
                    assert slots == refs
                    result['stream_sha256'] = sha(stream)
                    result['header'] = headers[-1]
                    record([avm,'--rawvideo','--summary',f'--output-bit-depth={depth}','-o',yuv,obu],d,variant+'.dec')
                    raw = yuv.read_bytes()
                    assert len(raw) == n*(last+1)
                    if prefix is None:
                        source_images = [raw[i*n:(i+1)*n] for i in refs]
                        assert source_images[0] != source_images[1]
                        expected = predict_prefix(source_images,cols,rows,plan,mvs,depth,chroma)
                        (d/'expected-final.yuv').write_bytes(expected)
                        entry['expected_sha256'] = sha(expected)
                        entry['reference_sha256s'] = [sha(pic) for pic in source_images]
                        prefix = raw[:-n]
                    assert prefix == raw[:-n], 'prefix changed'
                    recon = raw[-n:]
                    difference = sum(a!=b for a,b in zip(expected,recon,strict=True))
                    result.update(status='EXACT' if not difference else 'MISMATCH', differing_bytes=difference,
                                  first_difference=first_difference(expected,recon,width,height,depth,chroma), final_sha256=sha(recon))
                except (OSError, RuntimeError, AssertionError, subprocess.SubprocessError) as exc:
                    result.update(status='REJECTED', error=str(exc))
            print(name, {v:r['status'] for v,r in entry['variants'].items()}, flush=True)
            save()
        gate_ok = all(row['variants']['normative']['status'] == 'EXACT' and
                      (args.integrated or all(row['variants'][v]['status'] == 'MISMATCH' for v in row['required_bad']))
                      for row in report['scenarios'])
        report['status'] = ('PASS_INTEGRATED_ADAPTIVE' if args.integrated else 'PASS_ARTIFACT_ONLY') if gate_ok else 'FAIL_DIFFERENTIAL_GATE'
    except (OSError, RuntimeError, AssertionError, ValueError, subprocess.SubprocessError) as exc:
        report.update(status='FAIL', error=str(exc))
        print(repr(exc), flush=True)
    save()
    return int(report['status'] not in ('PASS_ARTIFACT_ONLY', 'PASS_INTEGRATED_ADAPTIVE'))


if __name__ == '__main__':
    raise SystemExit(main())
