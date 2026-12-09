"""Interleaved A/B timing: the only valid way to compare two encoders on this host.

Cross-session timings drift by ~20% on this machine (same binary, same stream
SHA: 795.4 s on 11-15 vs 958.0 s on 11-18), so comparing a fresh candidate
against an older baseline number is meaningless. Instead every round alternates
A and B inside one time window and only the paired ratio is reported.

Both variants must produce the same stream SHA unless the candidate is
explicitly a non-bit-exact change (pass --allow-stream-diff); a differing SHA
without that flag is a hard error so an accidental semantic change cannot be
mistaken for a speed win.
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

OUT = REPO / 'artifacts/m62-ab'


def build(base_args, extra):
    return list(base_args) + list(extra)


def run(program, source, streams, qp, extra):
    stream = streams / f'run-{time.time_ns()}.obu'
    _, _, args = encoder_command(program, source, stream, qp, 'animation', 'animation', 1920, 1080)
    command = build(args, extra)
    started = time.perf_counter()
    with open(os.devnull, 'wb') as devnull:
        subprocess.run(command, stdout=devnull, stderr=subprocess.STDOUT, check=True)
    seconds = time.perf_counter() - started
    digest = m.sha(stream)
    size = stream.stat().st_size
    stream.unlink()
    return {'seconds': seconds, 'stream_sha256': digest, 'bytes': size}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--a', type=Path, required=True, help='baseline encoder')
    parser.add_argument('--b', type=Path, required=True, help='candidate encoder')
    parser.add_argument('--label', required=True)
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--qp', type=int, default=100)
    parser.add_argument('--source', type=Path,
                        default=REPO / 'tests/Sources/Intra/1080p-2D-01.y4m')
    parser.add_argument('--extra', nargs='*', default=[])
    parser.add_argument('--allow-stream-diff', action='store_true')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    work = OUT / args.label
    (work / 'streams').mkdir(parents=True, exist_ok=True)
    streams = work / 'streams'
    a_runs, b_runs = [], []
    # Warm both binaries once so page cache and frequency scaling are symmetric.
    warm = {'a': run(args.a, args.source, streams, args.qp, args.extra),
            'b': run(args.b, args.source, streams, args.qp, args.extra)}
    for index in range(args.rounds):
        # Alternate the order each round so a monotone trend cancels instead of
        # systematically favouring whichever binary always runs first.
        order = ['a', 'b'] if index % 2 == 0 else ['b', 'a']
        for which in order:
            program = args.a if which == 'a' else args.b
            result = run(program, args.source, streams, args.qp, args.extra)
            (a_runs if which == 'a' else b_runs).append(result)
    a_sha = {r['stream_sha256'] for r in a_runs}
    b_sha = {r['stream_sha256'] for r in b_runs}
    assert len(a_sha) == 1 and len(b_sha) == 1, 'timing repeats changed their own stream'
    same = a_sha == b_sha
    if not same and not args.allow_stream_diff:
        raise SystemExit(f'stream SHA differs ({sorted(a_sha)} vs {sorted(b_sha)}); '
                         'pass --allow-stream-diff for a non-bit-exact candidate')
    a_med = statistics.median(r['seconds'] for r in a_runs)
    b_med = statistics.median(r['seconds'] for r in b_runs)
    paired = [(x['seconds'], y['seconds']) for x, y in zip(a_runs, b_runs)]
    ratios = [y / x for x, y in paired]
    report = {'label': args.label,
              'a': {'path': str(args.a), 'sha256': m.sha(args.a), 'median_seconds': a_med,
                    'runs': a_runs, 'stream_sha256': sorted(a_sha)[0]},
              'b': {'path': str(args.b), 'sha256': m.sha(args.b), 'median_seconds': b_med,
                    'runs': b_runs, 'stream_sha256': sorted(b_sha)[0]},
              'warmup': warm,
              'same_stream': same, 'allow_stream_diff': args.allow_stream_diff,
              'speedup_a_over_b': a_med / b_med,
              'paired_ratios_b_over_a': ratios,
              'median_paired_ratio_b_over_a': statistics.median(ratios),
              'note': 'Interleaved same-window A/B; only these ratios are comparable. '
                      'Positive speedup fraction = (a-b)/a.'}
    m.save(work / 'ab.json', report)
    print(json.dumps({'label': args.label, 'same_stream': same,
                      'a_median': round(a_med, 2), 'b_median': round(b_med, 2),
                      'speedup_a_over_b': round(report['speedup_a_over_b'], 4),
                      'median_paired_ratio': round(report['median_paired_ratio_b_over_a'], 4)}))


if __name__ == '__main__':
    main()