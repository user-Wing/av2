"""Serial full-search size pilots, fixed decode and dual VMAF scoring."""
import json
from pathlib import Path
import subprocess
import sys
import time

REPO = Path(r'C:/Private/ffmpeg-native/deps-full/AV2/svt-av2')
sys.path.insert(0, str(REPO/'tools'))
import m61_screen as m


def main():
    out = Path(__file__).resolve().parent
    identity = json.loads((out/'identity.json').read_text(encoding='utf-8'))
    assert m.sha(__file__) == identity['runner_sha256']
    for name, digest in identity['frozen_source'].items():
        assert m.sha(out/'source'/name) == digest, name
    proto = json.loads((REPO/'tests/r13/protocol.json').read_text(encoding='utf-8'))
    programs = {k: proto['tools'][k] for k in ['aomenc', 'aomdec', 'avmdec', 'scorer']}
    for program in programs.values():
        assert m.sha(program['path']) == program['sha256']
    encoders = {name: out/f'build-{name}/bin/SvtAv2EncApp.exe' for name in identity['variants']}
    m.save(out/'programs.json', {k: dict(path=str(v), sha256=m.sha(v)) for k,v in encoders.items()})
    manifest = {r['file']: r for r in json.loads((REPO/'tests/Sources/Intra/manifest.json').read_text(encoding='utf-8'))}
    config = dict(programs=programs, models=proto['models'], aom_flags=proto['aom_flags'])
    original_command = m.encoder_command
    smoke = []
    crop = REPO/'artifacts/rect10x-20261031/crop64.y4m'
    for name, encoder in encoders.items():
        directory = out/'smoke'/name
        directory.mkdir(parents=True, exist_ok=True)
        stream, recon, decoded = [directory/p for p in ['stream.obu', 'internal.yuv', 'decoded.yuv']]
        _,_,command = original_command(encoder, crop, stream, 100, 'animation', 'animation', 1920, 1080, recon)
        decode = [programs['avmdec']['path'], '--rawvideo', '--output-bit-depth=10', '-o', str(decoded), str(stream)]
        for label, args in [('encode', command), ('decode', decode)]:
            with (directory/(label+'.log')).open('wb') as log:
                subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=600)
        assert decoded.stat().st_size == 64*64*3
        assert m.sha(recon) == m.sha(decoded), name
        smoke.append(dict(variant=name, encoder_sha256=m.sha(encoder), input_sha256=m.sha(crop), stream_sha256=m.sha(stream), reconstruction_sha256=m.sha(decoded), commands=[command,decode]))
        m.save(out/'smoke.json', smoke)
    rows = []
    jobs = [(resolution, name, 100) for resolution in ['1080p', '2160p'] for name in encoders]
    for resolution, name, q in jobs:
        source = REPO/f'tests/Sources/Intra/{resolution}-2D-01.y4m'
        assert m.sha(source) == manifest[source.name]['sha256']
        w,h,_ = m.read_y4m(source)
        program = dict(path=str(encoders[name]), sha256=m.sha(encoders[name]))
        config['programs']['baseline'] = program
        # Resolve the content profile exactly as the existing full-search baseline.
        m.encoder_command = original_command
        job = dict(id=f'{resolution}-{name}-q{q}', source=dict(path=str(source), sha256=m.sha(source), width=w, height=h, content='animation', group=resolution+'-2D'), profile='baseline', q=q)
        if job['id'] == '1080p-baseline-q100':
            # A baseline identity reproduction may already be running during builds.
            result_path = out/'points'/job['id']/'result.json'
            deadline = time.monotonic() + 10800
            while result_path.exists() and json.loads(result_path.read_text(encoding='utf-8'))['status'] == 'RUNNING':
                m.save(out/'status.json', dict(status='WAITING_INITIAL_BASELINE', current=job['id'], completed=len(rows), total=len(jobs)))
                if time.monotonic() > deadline:
                    raise TimeoutError('Initial baseline reproduction did not finish')
                time.sleep(2)
        m.save(out/'status.json', dict(status='RUNNING_SIZE_PILOTS', current=job['id'], completed=len(rows), total=len(jobs), speed_phase_started=False))
        r = m.execute(job, config, out)
        rows.append(r)
        m.save(out/'summary.json', rows)
        if r['status'] != 'PASS_FIXED_DECODE_SCORED':
            m.save(out/'status.json', dict(status='FAILED_REVIEW_REQUIRED', current=job['id'], completed=len(rows)))
            return 1
        if resolution == '1080p' and name == 'baseline':
            anchor = json.loads((REPO/'artifacts/m61-r1-pilot/baseline-q100-scored.json').read_text(encoding='utf-8'))
            assert r['stream_sha256'] == anchor['stream_sha256'], 'Full-search baseline identity mismatch'
            assert r['decoded_sha256'] == anchor['decoded_sha256'], 'Baseline reconstruction mismatch'
    m.save(out/'status.json', dict(status='PILOTS_COMPLETE_NOT_ACCEPTED', completed=len(rows), total=len(jobs), size_target_met=False, speed_phase_started=False))
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as error:
        m.save(Path(__file__).resolve().parent/'status.json', dict(status='FAILED_REVIEW_REQUIRED', error=repr(error)))
        raise
