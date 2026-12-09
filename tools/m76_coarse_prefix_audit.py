#!/usr/bin/env python3
"""Verify native prefix reuse on a true matched-stream pair, including RD winners."""
import argparse
import json
from pathlib import Path
import re

from m73_anchor_compare import load, verify

RD_FIELDS = ('frame','mode','candidates','forward','replay','D','Rq12','J','lambdaq8','full','partial','winner')
TRACE_FIELDS = ('hint','trees','rank_hits','leaf_hits','bytes')
RD = re.compile(r'rd ' + ' '.join(x+r'=(\d+)' for x in RD_FIELDS))
PREFIX = re.compile(r'inter_coarse_prefix ' + ' '.join(x+r'=(\d+)' for x in TRACE_FIELDS))


def rows(text, rex, fields):
    return [dict(zip(fields,map(int,t),strict=True)) for t in rex.findall(text)]


def compare(off, on):
    a,b=(load(x/'result.json') for x in (off,on))
    for key in ('frames','width','height','source','models','motion_opt','q','anchor_qp','key_qp','entropy_adapt',
                'stream_sha256','internal_sha256','decoded_sha256','bytes','v1','neg'):
        assert a[key]==b[key],key
    # Each manifest independently pins its metrics JSON. Raw report hashes
    # need not agree (libvmaf logs runtime-dependent throughput separately).
    assert verify(off,a)==verify(on,b), 'per-frame metrics differ'
    cmd = lambda p:next(c['command'][1:] for c in p['commands'] if c['stage']=='encode')
    ca,cb=map(cmd,(a,b))
    i,j=ca.index('--output'),ca.index('--export-recon'); assert cb[i]=='--output' and cb[j]=='--export-recon'
    assert all(x==y for k,(x,y) in enumerate(zip(ca,cb,strict=True)) if k not in (i+1,j+1))
    tx,ty=((d/'encode.log').read_text(errors='replace') for d in (off,on))
    ra,rb=(rows(t,RD,RD_FIELDS) for t in (tx,ty))
    assert [r['frame'] for r in ra]==[r['frame'] for r in rb]==list(range(a['frames']))
    for x,y in zip(ra,rb,strict=True):
        assert all(x[k]==y[k] for k in RD_FIELDS if k!='forward'),x['frame']
    pr=rows(ty,PREFIX,TRACE_FIELDS)
    assert not PREFIX.search(tx)
    assert [p['hint'] for p in pr]==[i & 255 for i in range(1,a['frames'])]
    for p,r in zip(pr,rb[1:],strict=True):
        assert p['trees']==r['full'] and p['rank_hits']==49*p['trees'] and p['leaf_hits']==34*p['trees']
    parent_forwards=sum(r['forward'] for r in ra[1:]); new_forwards=sum(r['forward'] for r in rb[1:]);
    assert 0 < new_forwards < parent_forwards and ra[0]==rb[0]
    return {'status':'PASS_EXACT_COARSE_PREFIX','frames':a['frames'],'stream_sha256':a['stream_sha256'],
            'recon_sha256':a['decoded_sha256'],'frame_p_candidate_and_winner_stats_exact':True,
            'forward_calls_P':{'off':parent_forwards,'on':new_forwards,'ratio':new_forwards/parent_forwards},
            'prefix':{'trees':sum(r['trees'] for r in pr),'rank_hits':sum(r['rank_hits'] for r in pr),
                      'leaf_hits':sum(r['leaf_hits'] for r in pr),'scratch_bytes':max(p['bytes'] for p in pr)},
            'details':{'off':ra,'on':rb,'prefix':pr}}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('off','on','out'):
        p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    r=compare(a.off,a.on)
    a.out.write_text(json.dumps(r,indent=2)+'\n',encoding='utf8')
    print(r['status'],r['forward_calls_P'],r['prefix'])


if __name__=='__main__':
    main()
