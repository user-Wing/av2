"""Second spatial-RD trial using unnormalised AVM-like MB weights.

Only new artifacts are written. The frozen first-round encoder is reused after
checking its identity. Scores are pilot evidence, not matched-quality acceptance.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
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

OUT = REPO / 'artifacts/m62-avm-rd-20261115'
OLD = REPO / 'artifacts/m62-spatial-20261107'


def prepare():
    OUT.mkdir(exist_ok=False)
    encoder = OUT / 'SvtAv2EncApp.exe'
    shutil.copyfile(OLD / 'build/bin/SvtAv2EncApp.exe', encoder)
    proto = json.loads((REPO / 'tests/r13/protocol.json').read_text(encoding='utf-8'))
    config = {
        'programs': {'baseline': {'path': str(encoder), 'sha256': m.sha(encoder)},
                     **proto['tools']},
        'models': proto['models'], 'aom_flags': proto['aom_flags'],
        'first_round_encoder_sha256': m.sha(OLD / 'build/bin/SvtAv2EncApp.exe'),
        'first_round_summary_sha256': m.sha(OLD / 'summary.json'),
        'runner_sha256': m.sha(__file__),
        'method': ('Keep AVM fitted local weights without geometric normalisation; '
                   'compare raw and geometrically-normalised strengths. The first-round '
                   'map estimator is an approximation, not an AVM bit-exact port.'),
        'scope': 'Development 2D-01 Q100 direction pilots; no production default or target acceptance.',
    }
    manifest = {r['file']: r for r in json.loads((REPO / 'tests/Sources/Intra/manifest.json').read_text(encoding='utf-8'))}
    jobs = []
    import numpy as np
    for resolution in ['1080p', '2160p']:
        name = f'{resolution}-2D-01'
        source = REPO / f'tests/Sources/Intra/{name}.y4m'
        assert m.sha(source) == manifest[source.name]['sha256']
        data = json.loads((OLD / 'maps-unclipped' / name / 'map.json').read_text(encoding='utf-8'))
        assert data['source_sha256'] == m.sha(source)
        raw = np.array([r['weight'] for r in data['rows']], dtype=np.float64)
        assert raw.size == (data['dimensions'][0] // 64) * ((data['dimensions'][1] + 63) // 64)
        assert np.all(raw > 0) and np.all(raw < 20)
        maps = {}
        for variant, power, normalize in [('raw025', .25, False), ('raw050', .5, False),
                                          ('raw100', 1., False), ('norm050', .5, True)]:
            weights = raw ** power
            if normalize:
                weights /= np.exp(np.mean(np.log(weights)))
            # The existing private core accepts only [0.5,2] in Q8. This is
            # retained unchanged; raw100 is a bounded AVM-like approximation.
            values = np.rint(np.clip(weights, .5, 2.) * 256).astype('<u2')
            path = OUT / f'{name}-{variant}.bin'
            path.write_bytes(values.tobytes())
            maps[variant] = {'path': str(path), 'sha256': m.sha(path),
                             'minimum': int(values.min()), 'maximum': int(values.max()),
                             'geometric_mean': float(np.exp(np.mean(np.log(values / 256.))))}
            job = {'id': f'{resolution}-{variant}-q100', 'profile': 'baseline', 'q': 100,
                   'source': {'path': str(source), 'sha256': m.sha(source),
                              'width': data['dimensions'][0], 'height': data['dimensions'][1],
                              'content': 'animation', 'group': resolution + '-2D'},
                   'map': maps[variant]}
            binding = OUT / 'points' / job['id']
            binding.mkdir(parents=True)
            m.save(binding / 'map-binding.json', maps[variant])
            jobs.append(job)
        m.save(OUT / f'{name}-map-audit.json', maps)
    m.save(OUT / 'campaign.json', {**config, 'jobs': jobs})
    shutil.copyfile(__file__, OUT / 'runner-frozen.py')
    for helper in ['m61_screen.py', 'single_frame.py']:
        shutil.copyfile(REPO / 'tools' / helper, OUT / helper)
    return {**config, 'jobs': jobs}


def validate_config(config):
    assert m.sha(__file__) == config['runner_sha256']
    for tool in config['programs'].values():
        assert m.sha(tool['path']) == tool['sha256']


def execute(job, config):
    # Every point gets its own process environment, so parallel variants cannot
    # overwrite each other's map selection in the private first-round core.
    key = job['map']
    assert m.sha(key['path']) == key['sha256']
    result = m.execute(job, config, OUT)
    if result['status'] != 'PASS_FIXED_DECODE_SCORED':
        raise RuntimeError(job['id'] + ': ' + str(result.get('error')))
    print(json.dumps({'id': result['job']['id'], 'bytes': result['bytes'],
                      'v1': result['v1'], 'neg': result['neg']}), flush=True)


def spawn(job, config):
    env = os.environ.copy()
    env['SVT_AV2_M62_MAP'] = job['map']['path']
    with (OUT / 'points' / job['id'] / 'controller.log').open('wb') as log:
        completed = subprocess.run([sys.executable, '-B', str(OUT / 'runner-frozen.py'),
                                    '--execute', job['id']], env=env,
                                   stdout=log, stderr=subprocess.STDOUT, check=False)
    if completed.returncode:
        raise RuntimeError(f'{job["id"]}: controller exit {completed.returncode}')
    return json.loads((OUT / 'points' / job['id'] / 'result.json').read_text(encoding='utf-8'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--workers', type=int, choices=[1, 2, 4], default=4)
    parser.add_argument('--execute')
    args = parser.parse_args()
    config = prepare() if args.prepare else json.loads((OUT / 'campaign.json').read_text(encoding='utf-8'))
    if args.prepare:
        print(f'Prepared {len(config["jobs"])} pilots in {OUT}')
        return
    validate_config(config)
    if args.execute:
        job = next(j for j in config['jobs'] if j['id'] == args.execute)
        selected = os.environ.get('SVT_AV2_M62_MAP')
        assert selected is None or selected == job['map']['path']
        os.environ['SVT_AV2_M62_MAP'] = job['map']['path']
        execute(dict(job), config)
        return
    status = OUT / 'status.json'
    m.save(status, {'status': 'RUNNING', 'pid': os.getpid(), 'total': len(config['jobs']),
                    'completed': 0, 'updated_unix': time.time(), 'size_target_met': False})
    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(spawn, dict(job), config) for job in config['jobs']]
        for future in as_completed(futures):
            result = future.result()
            rows.append(result)
            m.save(OUT / 'summary.json', rows)
            m.save(status, {'status': 'RUNNING', 'pid': os.getpid(), 'total': len(config['jobs']),
                            'completed': len(rows), 'last': result['job']['id'], 'updated_unix': time.time(),
                            'size_target_met': False})
    m.save(status, {'status': 'PILOTS_COMPLETE_REVIEW_REQUIRED', 'pid': os.getpid(),
                    'total': len(rows), 'completed': len(rows), 'updated_unix': time.time(),
                    'size_target_met': False})


if __name__ == '__main__':
    main()
