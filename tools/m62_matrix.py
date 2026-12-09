"""Search-space combination matrix: same frozen program, same source/models, different CLI budgets.

Each job is one (variant, qp) point. The encoder command is built from the frozen
baseline command with a per-variant ordered list of overrides, so diffs against
the baseline are explicit and auditable. Every point still requires fixed AVM
decode equality and dual VMAF scoring before it is usable evidence.

This tool is for matched-quality search-budget experiments; it does not accept a
partial result as a compression win.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
REPO = HERE.parent if HERE.name == 'tools' else HERE.parents[1]
sys.path.insert(0, str(REPO / 'tools'))
sys.path.insert(0, str(REPO / 'artifacts/m62-2d-size-20261106/python-deps'))
import m61_screen as m
from single_frame import read_y4m


def write_json(path, value):
    m.save(path, value)


def parse_overrides(pairs):
    """['--intra-joint','rd','--rd-mode','pruned'] -> [('--intra-joint','rd'), ...]"""
    assert len(pairs) % 2 == 0, 'overrides must be flag/value pairs'
    return [(pairs[i], pairs[i + 1]) for i in range(0, len(pairs), 2)]


def build_command(encoder, source, out, qp, content, overrides, recon=None):
    width, height, _ = m.read_y4m(source)
    selected = 'animation' if content == 'animation' and width == 1920 else 'photo'
    model = {'animation': 'avm-ai', 'photo': 'avm-ai150'}[selected]
    base = [str(encoder), '--input', str(source), '--output', str(out), '--still-picture',
            '--threads', '1', '--qp', str(qp), '--intra-select', 'cfl',
            '--partition-select', 'mixed8', '--rd-mode', 'fast', '--entropy-adapt', 'on',
            '--transform-select', 'full', '--coeff-opt', 'rdoq', '--angle-search', 'rd',
            '--mrl-search', 'rd', '--tree-refine', 'wide', '--cfl-search', 'rd',
            '--mhccp-search', 'rd', '--rd-lambda', model, '--content-type', content]
    for flag, value in overrides:
        if flag in base:
            base[base.index(flag) + 1] = value
        else:
            base += [flag, value]
    if recon is not None:
        base += ['--export-recon', str(recon)]
    return base


def prepare(args):
    out = args.out.resolve()
    out.mkdir(exist_ok=False)
    encoder = Path(args.encoder).resolve()
    source = Path(args.source).resolve()
    width, height, _ = m.read_y4m(source)
    assert (width, height) in [(1920, 1080), (3840, 2160)]
    manifest = {r['file']: r for r in json.loads((REPO / 'tests/Sources/Intra/manifest.json').read_text(encoding='utf-8'))}
    assert m.sha(source) == manifest[source.name]['sha256']
    proto = json.loads((REPO / 'tests/r13/protocol.json').read_text(encoding='utf-8'))
    for item in proto['tools'].values():
        assert m.sha(item['path']) == item['sha256']
    for group in proto['models'].values():
        for model in group.values():
            assert m.sha(model['path']) == model['sha256']
    frozen = out / 'SvtAv2EncApp.exe'
    shutil.copyfile(encoder, frozen)
    variants = []
    for item in args.variant:
        name, _, raw = item.partition(':')
        variants.append({'name': name, 'overrides': parse_overrides(raw.split(',') if raw else [])})
    jobs = []
    for variant in variants:
        for qp in args.qp:
            jobs.append({'id': f'{source.stem}-{variant["name"]}-q{qp}', 'qp': qp,
                         'variant': variant['name'], 'overrides': variant['overrides'],
                         'source': {'path': str(source), 'sha256': m.sha(source), 'width': width,
                                    'height': height, 'content': args.content,
                                    'group': f'{"2160p" if width == 3840 else "1080p"}-2D'}})
    config = {'programs': {'baseline': {'path': str(frozen), 'sha256': m.sha(frozen)}, **proto['tools']},
              'models': proto['models'], 'aom_flags': proto['aom_flags'], 'variants': variants,
              'jobs': jobs, 'runner_sha256': m.sha(__file__),
              'scope': 'Matched-quality search-budget matrix; single point is not band acceptance.'}
    write_json(out / 'campaign.json', config)
    shutil.copyfile(__file__, out / 'runner-frozen.py')
    for name in ['m61_screen.py', 'single_frame.py', 'quality_control.py']:
        shutil.copyfile(REPO / 'tools' / name, out / name)
    print(f'Prepared {len(jobs)} jobs ({len(variants)} variants x {len(args.qp)} qp) in {out}')


def encode_and_score(out, job, config):
    directory = out / 'points' / job['id']
    directory.mkdir(parents=True, exist_ok=True)
    result_path = directory / 'result.json'
    if result_path.exists():
        old = json.loads(result_path.read_text(encoding='utf-8'))
        if old['status'] == 'PASS_FIXED_DECODE_SCORED':
            return old
        # A failed attempt is retried only after its own artifacts are cleared,
        # so a stale partial file can never be scored as this job's output.
        for name in ('stream.obu', 'internal.yuv', 'decoded.yuv', 'metrics.json',
                     'result.json', 'score.log', 'encode.log', 'decode.log'):
            (directory / name).unlink(missing_ok=True)
    source = job['source']
    encoder = config['programs']['baseline']
    stream = directory / 'stream.obu'
    internal = directory / 'internal.yuv'
    decoded = directory / 'decoded.yuv'
    command = build_command(encoder['path'], source['path'], stream, job['qp'], source['content'],
                            job['overrides'], recon=internal)
    result = {'job': job, 'status': 'RUNNING', 'quality_acceptance': 'SEARCH_BUDGET_MATRIX', 'commands': []}
    write_json(result_path, result)

    def run(args, label, timeout=14400, env=None):
        started = time.perf_counter()
        entry = {'command': [str(a) for a in args], 'label': label}
        result['commands'].append(entry)
        with (directory / f'{label}.log').open('wb') as log:
            proc = subprocess.run(entry['command'], cwd=directory, stdout=log,
                                  stderr=subprocess.STDOUT, timeout=timeout, env=env)
        entry['exit_code'] = proc.returncode
        entry['seconds'] = time.perf_counter() - started
        proc.check_returncode()
        return entry

    env = {k: v for k, v in os.environ.items() if not k.startswith('SVT_AV2_TEST_')}
    try:
        assert m.sha(source['path']) == source['sha256']
        width, height, payload = read_y4m(source['path'])
        (directory / 'reference.yuv').write_bytes(payload)
        run(command, 'encode', env=env)
        run([config['programs']['avmdec']['path'], '--rawvideo', '--output-bit-depth=10',
             '-o', str(decoded), str(stream)], 'decode')
        assert decoded.stat().st_size == width * height * 3
        assert m.sha(decoded) == m.sha(internal), 'reconstruction mismatch'
        model_group = config['models']['1080' if width == 1920 else '2160']
        for metric in ('v1', 'neg'):
            shutil.copyfile(model_group[metric]['path'], directory / f'{metric}.json')
        run([config['programs']['scorer']['path'], '--reference', 'reference.yuv',
             '--distorted', 'decoded.yuv', '--width', str(width), '--height', str(height),
             '--pixel_format', '420', '--bitdepth', '10', '--model', 'path=v1.json:name=v1',
             '--model', 'path=neg.json:name=neg', '--threads', '1', '--json', '--output', 'metrics.json'], 'score')
        pooled = json.loads((directory / 'metrics.json').read_text(encoding='utf-8'))['pooled_metrics']
        result.update(status='PASS_FIXED_DECODE_SCORED', bytes=stream.stat().st_size,
                      v1=pooled['v1']['mean'], neg=pooled['neg']['mean'],
                      stream_sha256=m.sha(stream), decoded_sha256=m.sha(decoded))
        write_json(result_path, result)
        for name in ('reference.yuv', 'decoded.yuv', 'internal.yuv'):
            (directory / name).unlink(missing_ok=True)
    except Exception as error:  # keep the failure visible, never rewrite as success
        result.update(status='FAILED', error=repr(error))
        write_json(result_path, result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--encoder')
    parser.add_argument('--source')
    parser.add_argument('--variant', action='append', default=[],
                        help='name:flag,value,flag,value ; empty override list = frozen baseline')
    parser.add_argument('--qp', type=int, nargs='+', default=[100])
    parser.add_argument('--content', default='animation')
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--execute')
    args = parser.parse_args()
    if args.prepare:
        assert args.encoder and args.source and args.variant
        prepare(args)
        return
    out = args.out.resolve()
    config = json.loads((out / 'campaign.json').read_text(encoding='utf-8'))
    assert m.sha(__file__) == config['runner_sha256']
    for item in config['programs'].values():
        assert m.sha(item['path']) == item['sha256']
    if args.execute:
        job = next(j for j in config['jobs'] if j['id'] == args.execute)
        result = encode_and_score(out, job, config)
        print(json.dumps({'id': job['id'], 'status': result['status'], 'bytes': result.get('bytes'),
                          'v1': result.get('v1'), 'neg': result.get('neg')}), flush=True)
        return 0 if result['status'] == 'PASS_FIXED_DECODE_SCORED' else 1
    status_path = out / 'status.json'
    write_json(status_path, {'status': 'RUNNING', 'pid': os.getpid(), 'total': len(config['jobs']),
                             'completed': 0, 'updated_unix': time.time()})
    rows, failures = [], []

    def spawn(job):
        log_dir = out / 'points' / job['id']
        log_dir.mkdir(parents=True, exist_ok=True)
        with (log_dir / 'controller.log').open('wb') as log:
            cp = subprocess.run([sys.executable, '-B', str(out / 'runner-frozen.py'), '--out', str(out),
                                 '--execute', job['id']], stdout=log, stderr=subprocess.STDOUT)
        return cp.returncode, json.loads((log_dir / 'result.json').read_text(encoding='utf-8'))

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(spawn, job) for job in config['jobs']]
        for future in as_completed(futures):
            code, result = future.result()
            rows.append(result)
            if code or result['status'] != 'PASS_FIXED_DECODE_SCORED':
                failures.append(result['job']['id'])
            write_json(out / 'summary.json', rows)
            write_json(status_path, {'status': 'RUNNING', 'pid': os.getpid(),
                                     'total': len(config['jobs']), 'completed': len(rows),
                                     'failures': failures, 'updated_unix': time.time()})
    write_json(status_path, {'status': 'FAILED_REVIEW_REQUIRED' if failures else 'MATRIX_COMPLETE_REVIEW_REQUIRED',
                             'pid': os.getpid(), 'total': len(rows), 'completed': len(rows),
                             'failures': failures, 'updated_unix': time.time()})
    return bool(failures)


if __name__ == '__main__':
    raise SystemExit(main())