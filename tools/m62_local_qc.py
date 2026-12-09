"""Regenerate a point's fixed-AVM reconstruction and run source-defined local QC."""
import argparse
import json
from pathlib import Path
import os
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parent if HERE.name == 'tools' else HERE.parents[1]
sys.path.insert(0, str(REPO / 'tools'))
sys.path.insert(0, str(REPO / 'artifacts/m62-2d-size-20261106/python-deps'))
import m61_screen as m


def decode(point, directory, tools):
    result = json.loads((point / 'result.json').read_text(encoding='utf-8'))
    avm_campaign = 'variant' in result
    aom = result.get('variant') == 'aom-p0' or result.get('job', {}).get('profile') == 'aom'
    assert result['status'] == ('SCORED' if avm_campaign else 'PASS_FIXED_DECODE_SCORED'), point
    decoder = tools['aomdec' if aom else 'avmdec']
    assert m.sha(decoder['path']) == decoder['sha256']
    if aom and avm_campaign:
        assert result['tools']['aomdec']['sha256'] == decoder['sha256']
    assert m.sha(point / 'stream.obu') == result['stream_sha256']
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / 'decoded.yuv'
    command = [decoder['path'], '--rawvideo', '--output-bit-depth=10', '-o', str(output), str(point / 'stream.obu')]
    with (directory / 'decode.log').open('wb') as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    assert m.sha(output) == result['decoded_sha256'], 'Fixed reconstruction identity mismatch'
    return result, output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--point', type=Path, required=True)
    parser.add_argument('--baseline-point', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--diagnostic-baseline', action='store_true',
                        help='Baseline is not quality-matched: do not label this as an acceptance gate.')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    proto = json.loads((REPO / 'tests/r13/protocol.json').read_text(encoding='utf-8'))
    result, decoded = decode(args.point, args.out / 'candidate', proto['tools'])
    source = Path(result['job']['source']['path'])
    width, height, payload = m.read_y4m(source)
    assert m.sha(source) == result['job']['source']['sha256']
    reference = args.out / 'reference.yuv'
    reference.write_bytes(payload)
    baseline = None
    if args.baseline_point:
        anchor, baseline = decode(args.baseline_point, args.out / 'baseline', proto['tools'])
        anchor_source = anchor['job']['source'] if 'job' in anchor else anchor['source']
        assert anchor_source['sha256'] == result['job']['source']['sha256']
        assert all(anchor['models'][m]['sha256'] == result['models'][m]['sha256'] for m in ('v1', 'neg'))
    qc = args.out / 'local-qc.json'
    command = [sys.executable, '-B', str(REPO / 'tools/quality_control.py'), '--reference', str(reference),
               '--reconstructed', str(decoded), '--width', str(width), '--height', str(height),
               '--content', 'animation', '--out', str(qc)]
    if baseline:
        command += ['--baseline', str(baseline)]
    env = os.environ.copy()
    env['PYTHONPATH'] = str(REPO / 'artifacts/m62-2d-size-20261106/python-deps')
    subprocess.run(command, check=True, env=env)
    m.save(args.out / 'manifest.json', {'point': str(args.point), 'result': result,
           'source_sha256': m.sha(source), 'reference_sha256': m.sha(reference),
           'candidate_decoded_sha256': m.sha(decoded),
           'baseline_point': str(args.baseline_point) if args.baseline_point else None,
           'baseline_decoded_sha256': m.sha(baseline) if baseline else None,
           'quality_matched_baseline': bool(args.baseline_point and not args.diagnostic_baseline),
           'scope': 'Local regression diagnostics; fixed reconstruction and source/model identity verified.'})
    print(qc.read_text(encoding='utf-8'))


if __name__ == '__main__':
    main()
