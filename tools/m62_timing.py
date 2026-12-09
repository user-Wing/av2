"""Serial baseline timing: warm-up plus interleaved repeats, no recon export.

Only the encode step is timed; the stream SHA is compared across repeats so a
timing run cannot silently change the bitstream. Times are diagnostic for the
search-budget work, not a formal speed acceptance.
"""
import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
REPO = HERE.parent if HERE.name == 'tools' else HERE.parents[1]
sys.path.insert(0, str(REPO / 'tools'))
import m61_screen as m
from single_frame import encoder_command

OUT = REPO / 'artifacts/m62-timing'


def run_once(encoder, source, out, qp, extra):
    stream = out / f'run-{time.time_ns()}.obu'
    _, _, cmd = encoder_command(encoder, source, stream, qp, 'animation', 'animation', 1920, 1080)
    cmd = [c for c in cmd] + list(extra)
    started = time.perf_counter()
    with open(os.devnull, 'wb') as devnull:
        subprocess.run(cmd, stdout=devnull, stderr=subprocess.STDOUT, check=True)
    elapsed = time.perf_counter() - started
    digest = m.sha(stream)
    size = stream.stat().st_size
    stream.unlink()
    return {'seconds': elapsed, 'stream_sha256': digest, 'bytes': size}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--encoder', type=Path, required=True)
    parser.add_argument('--source', type=Path,
                        default=REPO / 'tests/Sources/Intra/1080p-2D-01.y4m')
    parser.add_argument('--qp', type=int, default=100)
    parser.add_argument('--repeat', type=int, default=3)
    parser.add_argument('--label', required=True)
    parser.add_argument('--extra', nargs='*', default=[])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    work = OUT / args.label
    work.mkdir(exist_ok=True)
    manifest = {'label': args.label, 'encoder': {'path': str(args.encoder),
                                                 'sha256': m.sha(args.encoder)},
                'source': {'path': str(args.source), 'sha256': m.sha(args.source)},
                'qp': args.qp, 'extra_args': args.extra, 'warmup_done': True,
                'note': 'Serial, no recon export, stream SHA compared across runs.'}
    runs = [dict(run_once(args.encoder, args.source, work, args.qp, args.extra), kind='warmup')]
    for index in range(args.repeat):
        runs.append(dict(run_once(args.encoder, args.source, work, args.qp, args.extra),
                         kind=f'repeat-{index + 1}'))
    timed = [r for r in runs if r['kind'] != 'warmup']
    assert len({r['stream_sha256'] for r in runs}) == 1, 'timing repeats changed the bitstream'
    manifest['runs'] = runs
    manifest['median_seconds'] = statistics.median(r['seconds'] for r in timed)
    manifest['min_seconds'] = min(r['seconds'] for r in timed)
    manifest['bytes'] = runs[0]['bytes']
    manifest['stream_sha256'] = runs[0]['stream_sha256']
    m.save(work / 'timing.json', manifest)
    print(json.dumps({k: manifest[k] for k in
                      ('label', 'median_seconds', 'min_seconds', 'bytes', 'stream_sha256')}))


if __name__ == '__main__':
    main()