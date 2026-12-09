"""Frozen candidate encoder queue with fixed AVM decode and dual VMAF scoring.

This wrapper reuses m61_screen for each child process. Candidate programs and
inputs are hashed before execution; no completed point is silently replaced.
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
import m61_screen as m


def write_json(path, value):
    m.save(path, value)


def prepare(args):
    out = args.out.resolve()
    out.mkdir(exist_ok=False)
    program = Path(args.encoder).resolve()
    source = Path(args.source).resolve()
    width, height, _ = m.read_y4m(source)
    assert (width, height) in [(1920, 1080), (3840, 2160)]
    assert source.stem == f'{"1080p" if width == 1920 else "2160p"}-2D-{args.sample:02}'
    content = 'animation'
    manifest = {r['file']: r for r in json.loads((REPO / 'tests/Sources/Intra/manifest.json').read_text(encoding='utf-8'))}
    assert m.sha(source) == manifest[source.name]['sha256']
    proto = json.loads((REPO / 'tests/r13/protocol.json').read_text(encoding='utf-8'))
    for item in proto['tools'].values():
        assert m.sha(item['path']) == item['sha256']
    for model_group in proto['models'].values():
        for model in model_group.values():
            assert m.sha(model['path']) == model['sha256']
    frozen = out / 'SvtAv2EncApp.exe'
    shutil.copyfile(program, frozen)
    jobs = []
    for q in args.qp:
        jobs.append({'id': f'{source.stem}-{args.label}-q{q}', 'profile': 'baseline', 'q': q,
                     'source': {'path': str(source), 'sha256': m.sha(source), 'width': width,
                                'height': height, 'content': content, 'group': f'{"2160p" if width == 3840 else "1080p"}-2D'}})
    config = {'label': args.label, 'sample_policy': 'Specified frozen source; not holdout unless source index 17-20.',
              'programs': {'baseline': {'path': str(frozen), 'sha256': m.sha(frozen)}, **proto['tools']},
              'models': proto['models'], 'aom_flags': proto['aom_flags'], 'jobs': jobs,
              'runner_sha256': m.sha(__file__), 'scope': 'FULL_FRAME_PILOT_NO_AUTOMATIC_TARGET_ACCEPTANCE'}
    write_json(out / 'campaign.json', config)
    shutil.copyfile(__file__, out / 'runner-frozen.py')
    for name in ['m61_screen.py', 'single_frame.py']:
        shutil.copyfile(REPO / 'tools' / name, out / name)
    print(f'Prepared {len(jobs)} jobs in {out}')


def execute(out, job, config):
    result = m.execute(job, config, out)
    print(json.dumps({'id': job['id'], 'status': result['status'], 'bytes': result.get('bytes'),
                      'v1': result.get('v1'), 'neg': result.get('neg'), 'error': result.get('error')}), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--encoder')
    parser.add_argument('--source')
    parser.add_argument('--sample', type=int, default=1)
    parser.add_argument('--label', default='candidate')
    parser.add_argument('--qp', type=int, nargs='+', default=[100])
    parser.add_argument('--workers', type=int, default=2, choices=[1, 2, 3, 4])
    parser.add_argument('--execute')
    args = parser.parse_args()
    if args.prepare:
        assert args.encoder and args.source
        prepare(args)
        return
    out = args.out.resolve()
    config = json.loads((out / 'campaign.json').read_text(encoding='utf-8'))
    assert m.sha(__file__) == config['runner_sha256']
    for item in config['programs'].values():
        assert m.sha(item['path']) == item['sha256']
    if args.execute:
        job = next(j for j in config['jobs'] if j['id'] == args.execute)
        result = execute(out, job, config)
        return 0 if result['status'] == 'PASS_FIXED_DECODE_SCORED' else 1
    status_path = out / 'status.json'
    write_json(status_path, {'status': 'RUNNING', 'pid': os.getpid(), 'total': len(config['jobs']),
                              'completed': 0, 'updated_unix': time.time(), 'target_accepted': False})
    rows = []
    failures = []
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
            write_json(status_path, {'status': 'RUNNING', 'pid': os.getpid(), 'total': len(config['jobs']),
                                      'completed': len(rows), 'failures': failures,
                                      'updated_unix': time.time(), 'target_accepted': False})
    write_json(status_path, {'status': 'FAILED_REVIEW_REQUIRED' if failures else 'PILOTS_COMPLETE_REVIEW_REQUIRED',
                              'pid': os.getpid(), 'total': len(rows), 'completed': len(rows), 'failures': failures,
                              'updated_unix': time.time(), 'target_accepted': False})
    return bool(failures)


if __name__ == '__main__':
    raise SystemExit(main())
