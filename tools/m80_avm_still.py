"""Run a one-frame AVM ablation or frozen AOM anchor with the r13 quality protocol.

This is a diagnostic point runner, not a matched-quality or speed verdict.
AVM output is checked against both its paired decoder and the frozen AV2 v1.0.0 decoder.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import time

from m61_screen import read_y4m, save, sha

REPO = Path(__file__).resolve().parents[1]
ABLATIONS = {
    'full': [],
    'qm12': ['--enable-qm=1', '--qm-min=12', '--qm-max=12'],
    'ssim': ['--tune=ssim'],
    'no-gdf': ['--enable-gdf=0'],
    'no-restoration': ['--enable-restoration=0'],
    'no-cdef': ['--enable-cdef=0'],
    'no-screen-predictors': ['--enable-intrabc=0', '--enable-palette=0'],
    'no-txpart': ['--enable-tx-partition=0'],
    'no-trellis': ['--enable-trellis-quant=0'],
    'no-tcq': ['--enable-tcq=0'],
    'no-sdp': ['--enable-sdp=0'],
    'no-rect': ['--enable-rect-partitions=0'],
    'max-block64': ['--max-partition-size=64'],
    'max-block32': ['--max-partition-size=32'],
    'no-ext-partitions': ['--enable-ext-partitions=0'],
    'dct': ['--use-intra-dct-only=1', '--enable-ist=0', '--enable-fsc=0'],
    'simple-pred': ['--enable-intra-dip=0', '--enable-ibp=0', '--enable-mrls=0'],
    'no-dip': ['--enable-intra-dip=0'],
    'no-ibp': ['--enable-ibp=0'],
    'no-mrls': ['--enable-mrls=0'],
    'no-edge-filter': ['--enable-intra-edge-filter=0'],
    'no-chroma-tools': ['--enable-cfl-intra=0', '--enable-mhccp=0', '--enable-cctx=0'],
    'no-cfl': ['--enable-cfl-intra=0', '--enable-mhccp=0'],
    'no-mhccp': ['--enable-mhccp=0'],
    'no-cctx': ['--enable-cctx=0'],
    'no-ist': ['--enable-ist=0'],
    'no-fsc': ['--enable-fsc=0'],
    'video-key': ['--force-video-mode=1'],
}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--avm-build', type=Path, help='Directory containing avmenc and avmdec')
    p.add_argument('--avm-source', type=Path, help='AVM worktree used to build the executables')
    p.add_argument('--aom', action='store_true')
    p.add_argument('--resolution', choices=[1080, 2160], type=int, required=True)
    p.add_argument('--sample', type=int, required=True)
    p.add_argument('--q', type=int, required=True, help='AVM qp or AOM cq-level (different scales)')
    p.add_argument('--speed', type=int, choices=range(10), default=9)
    p.add_argument('--case', choices=ABLATIONS, default='full')
    p.add_argument('--timeout', type=int, default=3600)
    args = p.parse_args()
    if args.timeout < 1 or not 1 <= args.sample <= 20:
        p.error('positive timeout and a 2D sample index in 1..20 are required')
    if args.aom and (args.avm_build or args.avm_source or args.case != 'full'):
        p.error('--aom cannot be combined with AVM identity or ablation flags')
    if not args.aom and not (args.avm_build and args.avm_source):
        p.error('both --avm-build and --avm-source are required for AVM')
    protocol = json.loads((REPO / 'tests/r13/protocol.json').read_text(encoding='utf-8'))
    manifest_path = REPO / 'tests/Sources/Intra/manifest.json'
    manifest = {row['file']: row for row in json.loads(manifest_path.read_text(encoding='utf-8'))}
    source = manifest_path.parent / f'{args.resolution}p-2D-{args.sample:02}.y4m'
    width, height, payload = read_y4m(source)
    if (width, height) not in [(1920, 1080), (3840, 2160)] or height != args.resolution:
        raise ValueError(f'Unexpected native geometry: {width}x{height}')
    source_sha = sha(source)
    if source_sha != manifest[source.name]['sha256']:
        raise ValueError('Source SHA differs from frozen manifest')
    models = protocol['models'][str(height)]
    tools = {name: protocol['tools'][name] for name in (
        ('aomenc', 'aomdec', 'scorer') if args.aom else ('avmdec', 'scorer'))}
    for item in [*tools.values(), *models.values()]:
        if sha(item['path']) != item['sha256']:
            raise ValueError(f'Frozen tool/model identity mismatch: {item["path"]}')
    variant = 'aom-p0' if args.aom else f'avm-p{args.speed}-{args.case}'
    directory = (args.out / f'{source.stem}-{variant}-q{args.q}').resolve()
    directory.mkdir(parents=True, exist_ok=False)
    result_path = directory / 'result.json'
    result = dict(status='RUNNING', variant=variant, q=args.q, commands=[], tools=tools,
                  models=models, quality_acceptance='DIAGNOSTIC_POINT_ONLY',
                  runner_sha256=sha(__file__),
                  source=dict(path=str(source), width=width, height=height, sha256=source_sha))
    save(result_path, result)

    def run(cmd: list, label: str) -> None:
        entry = dict(argv=list(map(str, cmd)), label=label)
        result['commands'].append(entry)
        save(result_path, result)
        started = time.perf_counter()
        try:
            with (directory / f'{label}.log').open('wb') as log:
                cp = subprocess.run(entry['argv'], cwd=directory, stdout=log, stderr=subprocess.STDOUT,
                                    timeout=args.timeout)
            entry['exit_code'] = cp.returncode
            cp.check_returncode()
        finally:
            entry['diagnostic_seconds'] = time.perf_counter() - started

    def decode(program: str, output: str, label: str) -> str:
        run([program, '--rawvideo', '--output-bit-depth=10', '-o', output, 'stream.obu'], label)
        reconstructed = directory / output
        if reconstructed.stat().st_size != len(payload):
            raise ValueError(f'{label}: output is not exactly one native 10-bit 420 frame')
        return sha(reconstructed)

    try:
        if args.aom:
            run([tools['aomenc']['path'], *protocol['aom_flags'], f'--cq-level={args.q}',
                 '-o', 'stream.obu', source], 'encode')
            result['decoded_sha256'] = decode(tools['aomdec']['path'], 'decoded.yuv', 'decode')
        else:
            enc, dec = [(args.avm_build / f'avm{name}.exe').resolve() for name in ('enc', 'dec')]
            avm_src = args.avm_source.resolve()
            result['avm_source'] = dict(path=str(avm_src), commit=subprocess.check_output(
                ['git', 'rev-parse', 'HEAD'], cwd=avm_src, text=True).strip(), changes=subprocess.check_output(
                ['git', 'status', '--porcelain', '--untracked-files=no'], cwd=avm_src, text=True).splitlines())
            tools.update(new_avmenc=dict(path=str(enc), sha256=sha(enc)),
                         new_avmdec=dict(path=str(dec), sha256=sha(dec)))
            for relative in ['config/avm_config.h', 'config/avm_version.h', 'CMakeCache.txt']:
                item = args.avm_build / relative
                if item.is_file():
                    result.setdefault('build_files', {})[relative] = dict(path=str(item.resolve()), sha256=sha(item))
            run([enc, '--threads=1', '--row-mt=0', f'--cpu-used={args.speed}', '--end-usage=q',
                 '--limit=1', '--passes=1', '--tile-columns=0', '--tile-rows=0', '--obu',
                 '--bit-depth=10', '--input-bit-depth=10', f'--qp={args.q}',
                 '--recon=internal.yuv', *ABLATIONS[args.case], '-o', 'stream.obu', source], 'encode')
            matched = decode(str(dec), 'decoded.yuv', 'decode-paired')
            result['decoded_sha256'] = matched
            result['encoder_recon_present'] = (directory / 'internal.yuv').stat().st_size > 0
            if result['encoder_recon_present'] and matched != sha(directory / 'internal.yuv'):
                raise ValueError('AVM encoder and paired decoder reconstructions differ')
            try:
                result['fixed_decoded_sha256'] = decode(tools['avmdec']['path'], 'fixed.yuv', 'decode-fixed')
                result['fixed_compatible'] = result['fixed_decoded_sha256'] == matched
            except (ValueError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                result['fixed_compatible'] = False
                result['fixed_decode_error'] = repr(exc)
        (directory / 'reference.yuv').write_bytes(payload)
        for name, spec in models.items():
            shutil.copyfile(spec['path'], directory / f'{name}.json')
        run([tools['scorer']['path'], '--reference', 'reference.yuv', '--distorted', 'decoded.yuv',
             '--width', width, '--height', height, '--pixel_format', '420', '--bitdepth', 10,
             '--model', 'path=v1.json:name=v1', '--model', 'path=neg.json:name=neg',
             '--threads', 1, '--json', '--output', 'metrics.json'], 'score')
        metrics = json.loads((directory / 'metrics.json').read_text(encoding='utf-8'))
        if len(metrics['frames']) != 1:
            raise ValueError('Expected exactly one scored frame')
        stream = directory / 'stream.obu'
        if sha(source) != source_sha or not stream.stat().st_size:
            raise ValueError('Source changed or bitstream is empty')
        result.update(status='SCORED', bytes=stream.stat().st_size, stream_sha256=sha(stream),
                      v1=metrics['pooled_metrics']['v1']['mean'], neg=metrics['pooled_metrics']['neg']['mean'])
        for name in ('reference.yuv', 'decoded.yuv', 'fixed.yuv', 'internal.yuv'):
            (directory / name).unlink(missing_ok=True)
    except Exception as exc:
        result.update(status='FAILED', error=repr(exc))
    save(result_path, result)
    print(json.dumps({k: result[k] for k in ('status', 'variant', 'q', 'bytes', 'v1', 'neg',
                                            'fixed_compatible', 'error') if k in result}, ensure_ascii=False))
    return int(result['status'] != 'SCORED')


if __name__ == '__main__':
    raise SystemExit(main())
