#!/usr/bin/env python3
"""Exercise actual native P-frame coefficient-tail edits and a fixed decoder."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess

from m64_inter_breakdown import frame_sizes
from m69_block_ref_smoke import FIXED_SHA, sha
from m71_projected_fine_smoke import invoke, make_source

TAIL_FIELDS = ('hint','trials','accepts','y','u','v','leaf16','leaf32','leaf64','zero','local_rate_saved_q12')
TAIL = re.compile(r'inter_tail ' + ' '.join(k + r'=(\d+)' for k in TAIL_FIELDS))


def trace(text, frames):
    rows = [dict(zip(TAIL_FIELDS, map(int, m), strict=True)) for m in TAIL.findall(text)]
    assert [r['hint'] for r in rows] == [i & 255 for i in range(1,frames)]
    for r in rows:
        assert r['trials'] >= r['accepts']
        assert bool(r['accepts']) == bool(r['local_rate_saved_q12']) == bool(r['y']+r['u']+r['v'])
        assert r['zero'] <= r['y']+r['u']+r['v']
    return {'per_p':rows, 'total':{k:sum(r[k] for r in rows) for k in TAIL_FIELDS[1:]}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--encoder', type=Path, required=True)
    p.add_argument('--decoder', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True)
    encoder, decoder = a.encoder.resolve(strict=True), a.decoder.resolve(strict=True)
    env = dict(os.environ, SVT_AV2_INTER_TAIL_TRACE='1')
    report = {'status':'RUNNING','encoder_sha256':sha(encoder),'fixed_avm_sha256':sha(decoder),'cases':[]}
    try:
        assert report['fixed_avm_sha256'] == FIXED_SHA
        cases = [('10b420-dual-16',216,184,16,10,'420',True),('8b420-single',192,128,16,8,'420',False),
                 ('10b444-dual-16',152,120,16,10,'444',True)]
        for name,w,h,n,depth,chroma,dual in cases:
            d = a.out/name
            d.mkdir()
            source = d/'input.y4m'
            make_source(source,w,h,n,depth,chroma)
            row = {'name':name,'status':'RUNNING','input_sha256':sha(source),'frames':n,'points':{}}
            report['cases'].append(row)
            blobs = {}
            for mode in ('off','rd'):
                stream,native,fixed=[d/f'{mode}-{x}' for x in ('stream.obu','native.yuv','fixed.yuv')]
                cmd = [encoder,'--input',source,'--output',stream,'--export-recon',native,'--frames',n,'--threads',1,
                       '--qp',98,'--key-qp',76,'--pred-structure','low-delay-p','--intra-select','adaptive',
                       '--partition-select','adaptive','--rd-mode','pruned','--deterministic','--motion-opt','quarter',
                       '--entropy-adapt','on','--inter-tail',mode]
                if dual:
                    cmd += ['--dual-ref-period',4,'--dual-ref-policy','block','--dual-ref-cadence','adaptive',
                            '--anchor-qp',88,'--inter-fine','rd']
                invoke(cmd,d,f'encode-{mode}',env)
                text = (d/f'encode-{mode}.stderr.log').read_text(errors='replace')
                item = {'bytes':stream.stat().st_size,'stream_sha256':sha(stream)}
                row['points'][mode] = item
                if mode == 'rd':
                    item['trace'] = trace(text,n)
                    assert item['trace']['total']['accepts'] > 0, name
                else:
                    assert not TAIL.search(text)
                data = stream.read_bytes()
                wire = frame_sizes(data,(w,h,depth))
                assert len(wire) == n
                blobs[mode] = (data, wire[1]['offset'])
                invoke([decoder,'--rawvideo','--summary',f'--output-bit-depth={depth}','-o',fixed,stream],d,f'decode-{mode}',env)
                assert native.stat().st_size == fixed.stat().st_size == 3*w*h*n*(2 if depth==10 else 1)//(2 if chroma=='420' else 1)
                item.update(native_sha256=sha(native),fixed_recon_sha256=sha(fixed))
                assert item['native_sha256'] == item['fixed_recon_sha256'], (name, mode)
            assert blobs['off'][0][:blobs['off'][1]] == blobs['rd'][0][:blobs['rd'][1]], 'KEY changed'
            assert blobs['off'][0] != blobs['rd'][0], 'test never changed stream'
            row.update(status='PASS_EXACT_TAIL',key_identical=True)
            print(name,row['points']['rd']['trace']['total'],flush=True)
        assert sum(case['points']['rd']['trace']['total']['leaf16'] for case in report['cases']) > 0
        report['status'] = 'PASS_NATIVE_INTER_TAIL'
    except (AssertionError,OSError,ValueError,subprocess.SubprocessError) as e:
        report.update(status='FAIL',error=repr(e))
        print(repr(e),flush=True)
    (a.out/'result.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    return int(report['status'] != 'PASS_NATIVE_INTER_TAIL')


if __name__ == '__main__':
    raise SystemExit(main())
