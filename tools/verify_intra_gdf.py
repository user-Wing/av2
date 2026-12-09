"""Check frame-wide KEY GDF against the fixed AVM decoder at stripe, SB and QP boundaries."""
import argparse
import array
import json
import os
from pathlib import Path
import subprocess
import sys

from m61_screen import save, sha


def write_source(path, width, height, depth):
    samples = array.array('H' if depth == 10 else 'B')
    for plane in range(3):
        for y in range(height >> bool(plane)):
            for x in range(width >> bool(plane)):
                samples.append(((17*x + 23*y + 13*((x*y) % 19) + 37*plane) & 255) << (depth-8))
    if sys.byteorder != 'little':
        samples.byteswap()
    chroma = '420p10' if depth == 10 else '420jpeg'
    with path.open('xb') as out:
        out.write(f'YUV4MPEG2 W{width} H{height} F24:1 Ip A1:1 C{chroma}\nFRAME\n'.encode())
        samples.tofile(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--encoder', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    proto = Path(__file__).resolve().parents[1]/'tests/r13/protocol.json'
    decoder = json.loads(proto.read_text(encoding='utf-8'))['tools']['avmdec']
    assert sha(decoder['path']) == decoder['sha256']
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(encoder_sha256=sha(args.encoder), decoder=decoder, rows=[])
    clean = {k:v for k,v in os.environ.items() if not k.startswith('SVT_AV2_')}
    for width, height, depth, q in [(64,56,8,146), (72,64,8,147), (80,120,10,171),
                                     (80,128,10,172), (24,2160,10,104)]:
        d = args.out/f'{width}x{height}-b{depth}-q{q}'
        d.mkdir()
        source = d/'source.y4m'
        write_source(source, width, height, depth)
        row = dict(case=d.name, source_sha256=sha(source))
        for scope in ('off','key'):
            stream, recon, decoded = [d/f'{scope}.{ext}' for ext in ('obu','yuv','decoded.yuv')]
            command = [args.encoder, '--input', source, '--output', stream, '--export-recon', recon,
                       '--still-picture', '--threads', '1', '--qp', str(q), '--intra-select', 'cfl',
                       '--partition-select', 'mixed8', '--rd-mode', 'fast', '--entropy-adapt', 'on',
                       '--transform-select', 'full', '--coeff-opt', 'rdoq', '--angle-search', 'rd',
                       '--mrl-search', 'rd', '--tree-refine', 'wide', '--cfl-search', 'rd',
                       '--mhccp-search', 'rd', '--rd-lambda', 'avm-ai']
            with (d/f'{scope}.log').open('wb') as log:
                subprocess.run(command, env=dict(clean,SVT_AV2_GDF=scope), stdout=log,
                               stderr=subprocess.STDOUT, check=True)
                subprocess.run([decoder['path'],'--rawvideo',f'--output-bit-depth={depth}',
                                '-o',decoded,stream],stdout=log,stderr=subprocess.STDOUT,check=True)
            assert decoded.stat().st_size == width*height*3//2*(2 if depth==10 else 1)
            assert sha(decoded) == sha(recon), d
            row[scope] = dict(stream=sha(stream), pixels=sha(decoded))
        assert row['off']['stream'] != row['key']['stream'] and row['off']['pixels'] != row['key']['pixels'], d
        report['rows'].append(row)
        save(args.out/'results.json',report)
        print('PASS', d.name, flush=True)


if __name__ == '__main__':
    main()

