#!/usr/bin/env python3
"""Audit two nested diagnostic timers for a complete low-delay short encode."""
import argparse
import hashlib
import json
from pathlib import Path
import re

FRAME = ('total','refs_qp','recon_rd','formal_writer','dpb','publish')
RD = ('setup','sb_loop','coarse','integer_me','half','quarter','long_ref','fine','fine_screen','skip','tail',
      'final','forward_path','inverse_path','rate_trials')
PARTITION = ('coarse','half','quarter','long_ref','fine','skip','tail','final')
HOTSPOTS = ('forward_path','inverse_path','rate_trials')


def parse(text, layer, index, fields):
    marker = f'inter_profile_{layer}'
    pattern = re.compile(rf'{marker} kind=(KEY|P) {index}=(\d+) clock=(\w+) units=ns '
                         + ' '.join(key+r'=(\d+)' for key in fields))
    rows = []
    for m in pattern.finditer(text):
        kind, n, clock, *values = m.groups()
        rows.append({'kind':kind,index:int(n),'clock':clock,**dict(zip(fields,map(int,values),strict=True))})
    assert len(rows)==text.count(marker), f'truncated or unrecognized {layer} diagnostics'
    return rows


def audit(log, point, stream):
    src = json.loads(point.read_text(encoding='utf8'))
    expected = src['frames']
    assert src['decoder_exact'] and src['status']=='PASS_FIXED_DECODE_SCORED'
    sha = hashlib.sha256(stream.read_bytes()).hexdigest()
    assert sha==src['stream_sha256'] and stream.stat().st_size==src['bytes']
    text = log.read_text(encoding='utf8',errors='strict')
    f,rd = parse(text,'frame','frame',FRAME),parse(text,'rd','hint',RD)
    assert len(f)==len(rd)==expected and expected>=2
    for i,(a,b) in enumerate(zip(f,rd,strict=True)):
        assert a['frame']==i and b['hint']==i%256 and a['clock']==b['clock']==f[0]['clock']
        assert a['kind']==b['kind']==('P' if i else 'KEY')
        assert 0 <= a['total']-sum(a[k] for k in FRAME[1:]) <= len(FRAME)
        assert 0 < b['setup']+b['sb_loop'] <= a['recon_rd']
        assert sum(b[k] for k in PARTITION)<=b['sb_loop'] and sum(b[k] for k in HOTSPOTS)<=b['sb_loop']
        assert b['integer_me']<=b['coarse'] and b['fine_screen']<=b['fine']
    fs={k:sum(r[k] for r in f[1:]) for k in FRAME}
    rs={k:sum(r[k] for r in rd[1:]) for k in RD}
    out={'status':'PASS_DIAGNOSTIC_PROFILE_EXACT','clock':f[0]['clock'],'frames':expected,'stream_sha256':sha,
         'p_sums_ns':{'frame':fs,'rd':rs},'p_frame_shares':{k:fs[k]/fs['total'] for k in FRAME[1:]},
         'p_rd_phase_shares':{k:rs[k]/rs['sb_loop'] for k in PARTITION},
         'p_rd_nested_hotspots':{k:rs[k]/rs['sb_loop'] for k in (*HOTSPOTS,'integer_me','fine_screen')},
         'notes':'Measured with instrumentation enabled. RD setup/SB loop contained in frame reconstruction. Hotspots are nested in RD phases and not additive with phase shares. No source I/O or isolated speed claim.',
         'per_frame':f,'per_rd':rd}
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for field in ('log','point','stream','out'):
        p.add_argument(f'--{field}',required=True,type=Path)
    args=p.parse_args()
    report=audit(args.log,args.point,args.stream)
    args.out.write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print(json.dumps({k:report[k] for k in ('p_frame_shares','p_rd_phase_shares','p_rd_nested_hotspots')},indent=2))


if __name__=='__main__':
    main()
