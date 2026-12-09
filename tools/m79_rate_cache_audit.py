#!/usr/bin/env python3
"""Replay one verified point, audit exact coarse-rate prefix counts and phase time."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess

from m63_inter_ab import load_point
from m63_inter_point import file_sha
from m75_inter_profile import audit as audit_profile

TRACE = re.compile(r'inter_coarse_rate hint=(\d+) trees=(\d+) candidates=(\d+) leaves=(\d+) '
                   r'events=(\d+) bytes=(\d+) verified=(\d+)')
SPLIT_TIME = re.compile(r'inter_profile_coarse_rate hint=(\d+) setup_ns=(\d+) trial_ns=(\d+)')
FIELDS = ('hint', 'trees', 'candidates', 'leaves', 'events', 'bytes', 'verified')


def audit(point_path, encoder, dest, mode, profile, timeout):
    point, argv = load_point(point_path.resolve(strict=True))
    assert point['mode'] == 'svt' and point['decoder_exact'] is True
    assert point['frames'] >= 2
    encoder, dest = encoder.resolve(strict=True), dest.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    stream, log = dest / 'stream.obu', dest / 'trace.log'
    argv[0] = str(encoder)
    argv[argv.index('--output') + 1] = str(stream)
    environment = {k: v for k, v in os.environ.items() if not k.upper().startswith('SVT_AV2_TEST_')}
    environment['SVT_AV2_INTER_COARSE_RATE_TRACE'] = '1'
    with (dest / 'stdout.log').open('xb') as stdout, log.open('xb') as stderr:
        subprocess.run(argv, cwd=dest, env=environment, stdout=stdout, stderr=stderr, check=True, timeout=timeout)
    sha = file_sha(stream)
    assert stream.stat().st_size == point['bytes'] and sha == point['stream_sha256'], 'whole stream drifted'
    text = log.read_text(encoding='utf-8')
    rows = [dict(zip(FIELDS, map(int, m.groups()), strict=True)) for m in TRACE.finditer(text)]
    assert len(rows) == text.count('inter_coarse_rate hint='), 'incomplete rate trace'
    result = {'status': 'PASS_COARSE_RATE_STREAM_EXACT', 'mode': mode, 'encoder_sha256': file_sha(encoder),
              'command': argv, 'input_sha256': point['input_sha256'], 'frames': point['frames'],
              'bytes': point['bytes'], 'stream_sha256': sha, 'trace': rows}
    if mode == 'off':
        assert not rows, 'off unexpectedly used the cache'
    else:
        assert len(rows) == point['frames'] - 1, 'missing trace or unexpected cache fallback'
        for i, r in enumerate(rows, 1):
            assert r['hint'] == i % 256 and r['trees'] > 0 and r['bytes'] == rows[0]['bytes']
            assert r['verified'] == (mode == 'verify')
            assert (r['candidates'], r['leaves'], r['events']) == tuple(r['trees'] * n for n in (16, 30, 21)), r
        result['scratch_bytes'] = rows[0]['bytes']
        result['totals'] = {k: sum(r[k] for r in rows) for k in ('trees', 'candidates', 'leaves', 'events')}
        result['legacy_equivalent_writer_calls'] = {'leaves': result['totals']['trees'] * 64,
                                                   'events': result['totals']['trees'] * 112}
    phase_rows = [tuple(map(int, m.groups())) for m in SPLIT_TIME.finditer(text)]
    if profile:
        prof = audit_profile(log, point_path, stream)
        assert len(phase_rows) == point['frames'] - 1
        for i, (hint, setup, trial) in enumerate(phase_rows, 1):
            assert hint == i % 256 and trial > 0 and ((setup > 0) == (mode != 'off'))
            r = prof['per_rd'][i]
            assert setup + trial <= r['coarse'] and trial <= r['rate_trials'] + r['sb_loop'] // 40
        result.update(profile=prof,
                      split_rate_setup_ns=sum(r[1] for r in phase_rows),
                      split_rate_trial_ns=sum(r[2] for r in phase_rows))
    else:
        assert not phase_rows, 'unexpected timing instrumentation'
    with (dest / 'audit.json').open('x', encoding='utf8') as f:
        json.dump(result, f, indent=2)
        f.write('\n')
    print(json.dumps({k: v for k, v in result.items() if k not in ('command', 'trace', 'profile')}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('point', 'encoder', 'out'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--mode', choices=('on', 'off', 'verify'), required=True)
    p.add_argument('--profile', action='store_true')
    p.add_argument('--timeout', type=int, default=3600)
    a = p.parse_args()
    if a.profile and a.mode == 'verify':
        p.error('verification work is not timed')
    audit(a.point, a.encoder, a.out, a.mode, a.profile, a.timeout)


if __name__ == '__main__':
    main()
