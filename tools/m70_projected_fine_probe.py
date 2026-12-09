#!/usr/bin/env python3
"""Artifact-only projected fine inter wire gate, with independent 10b420 pixels."""
import argparse
import json
import os
from pathlib import Path
import subprocess

from m67_two_refs_probe import FIXED, sha
from m68_mvp_probe import VCVARS, first_difference
import m68_mvp_probe
from m64_inter_breakdown import frame_sizes

DRIVER = r'''
#include "keyframe.h"
#include "motion_syntax.h"
#include <stdio.h>
#include <string.h>
#define MAX 256u
#define TRY(expr) do {int st=(expr);if(st){fprintf(stderr,"line %d status %d\n",__LINE__,st);return 1;}}while(0)
static SvtAv2BlockView leaves[MAX];
static size_t leaf_count;
static int collect(void* user, const SvtAv2BlockView* b) {
    (void)user;
    if (leaf_count>=MAX) return 1;
    leaves[leaf_count++]=*b;
    return 0;
}
int main(int argc, char** argv) {
    static uint8_t packet[524288];
    static SvtAv2TileCoeffBlock blocks[MAX*3u];
    static SvtAv2TileBlockMode modes[MAX], targets[MAX];
    static int32_t coeff[MAX*3u][1024];
    static SvtAv2MotionCell cells[MAX];
    uint16_t plan[4];
    unsigned width,height,last,seed,adaptive,rank_policy,raw_plan[4];
    uint32_t dist[2];
    FILE *spec=NULL,*out=NULL;
    if(argc!=3 || fopen_s(&spec,argv[1],"r") || !spec) return 2;
    if(fscanf_s(spec,"%u%u%u%u%u%u%u%u",&width,&height,&last,&dist[0],&dist[1],&seed,&adaptive,&rank_policy)!=8 ||
        !width || !height || last<=dist[1] || dist[0]>=dist[1]) return 2;
    SvtAv2FrameGeometry g;
    TRY(svt_av2_frame_geometry_init(&g,width,height,64u));
    const unsigned count=g.sb_cols*g.sb_rows;
    if(count>4u) return 2;
    for(unsigned i=0;i<count;++i){
        if(fscanf_s(spec,"%u",&raw_plan[i])!=1 || raw_plan[i]>UINT16_MAX) return 2;
        plan[i]=(uint16_t)raw_plan[i];
    }
    if(fclose(spec) || fopen_s(&out,argv[2],"wb") || !out) return 2;
    for(unsigned i=0;i<count;++i)
        TRY(svt_av2_partition_traverse_sb_plan(&g,i,plan,count,collect,NULL));
    SvtAv2MotionSyntax s;
    TRY(svt_av2_motion_syntax_init_precision(&s,width,height,2u));
    s.two_refs=1u; s.ref_distance[0]=dist[0]; s.ref_distance[1]=dist[1];
    for(size_t i=0;i<leaf_count;++i){
        const SvtAv2BlockView* b=&leaves[i];
        const unsigned val=(unsigned)i*57347u+seed*83719u+b->x*31711u+b->y*11597u;
        const unsigned rand=val*val*93283u+(val^((val<<17)|(val>>15)))*81971u;
        targets[i].is_inter=1u;
        targets[i].reference_rank=rank_policy==1 ? 0u : rank_policy==2 ? (unsigned)i&1u : (rand>>24)&1u;
        if(rank_policy==3 && b->x==24u && b->y==0u) targets[i].reference_rank=1u;
        if(rank_policy==3 && b->x==8u && b->y==0u) targets[i].reference_rank=1u;
        if(rank_policy==3 && b->x==16u && b->y==0u) targets[i].reference_rank=0u;
        int32_t x=0,y=0;
        const SvtAv2MotionPrefix p={leaves,cells,i};
        TRY(svt_av2_motion_predict(&s,b,targets[i].reference_rank,&p,&x,&y));
        int32_t dx=rank_policy==1 ? 0 : (int32_t)((rand>>13)%19u)-9;
        int32_t dy=rank_policy==1 ? 0 : (int32_t)((rand>>18)%19u)-9;
        if(rank_policy!=1 && i%7u==3u) dx=dy=0;
        if(x+2*dx>126 || x+2*dx< -126) {
            int32_t goal=x>=0 ? 126 : -126;
            if((goal-x)%2) goal+=x>=0 ? -1 : 1;
            dx=(goal-x)/2;
        }
        if(y+2*dy>126 || y+2*dy< -126) {
            int32_t goal=y>=0 ? 126 : -126;
            if((goal-y)%2) goal+=y>=0 ? -1 : 1;
            dy=(goal-y)/2;
        }
        targets[i].mv_x=x+2*dx; targets[i].mv_y=y+2*dy;
        cells[i]=(SvtAv2MotionCell){targets[i].mv_x,targets[i].mv_y,1u,
            (uint8_t)(1u+targets[i].reference_rank),(uint8_t)(dx!=0 || dy!=0),1u};
        printf("leaf %u %u %u %u %u %d %d %d %d\n",b->x,b->y,b->w,b->h,
            targets[i].reference_rank,targets[i].mv_x,targets[i].mv_y,x,y);
    }
    svt_av2_motion_syntax_free(&s);
    for(unsigned i=0;i<=last;++i){
        const int first=i==last-dist[1], second=i==last-dist[0];
        memset(modes,0,sizeof(modes));
        memset(coeff,0,sizeof(coeff));
        for(size_t l=0;l<leaf_count;++l){
            modes[l].is_inter=1u;
            if(i==last) modes[l]=targets[l];
            for(unsigned p=0;p<3u;++p){
                const size_t j=3u*l+p;
                const unsigned shift=p!=0u;
                blocks[j]=(SvtAv2TileCoeffBlock){0};
                blocks[j].plane=p;blocks[j].x=leaves[l].x>>shift;blocks[j].y=leaves[l].y>>shift;
                blocks[j].width=leaves[l].w>>shift;blocks[j].height=leaves[l].h>>shift;
                blocks[j].qcoeff=coeff[j];
                if(first || second){
                    const int pol=(l+p)%2 ? -1 : 1;
                    const unsigned w=blocks[j].width>32u ? 32u : blocks[j].width;
                    const unsigned h=blocks[j].height>32u ? 32u : blocks[j].height;
                    coeff[j][0]=pol*(first ? 14 : -19); coeff[j][1]=pol*(first ? -23 : 21);
                    coeff[j][w]=pol*(first ? 31 : -28); coeff[j][2u*w+2u]=pol*(first ? 9 : -10);
                    coeff[j][(h>7u ? 7u : h-1u)*w]=pol*(first ? 59 : -63);
                }
            }
        }
        size_t size=0;
        if(i==last){
            TRY(svt_av2_encode_packet_two_refs_projected(width,height,10u,1u,148u,i,blocks,leaf_count*3u,
                modes,leaf_count,0u,plan,count,adaptive,2u,1u,0u,dist,packet,sizeof(packet),&size));
        }else{
            const unsigned mask=first ? 3u : i && i<=last-dist[0] ? 1u : 0u;
            TRY(svt_av2_encode_packet_dual_ref(width,height,10u,1u,148u,i,blocks,leaf_count*3u,
                i ? modes : NULL,i ? leaf_count : 0u,0u,plan,count,0u,i ? 2u : 0u,i!=0u,mask,0u,
                packet,sizeof(packet),&size));
        }
        if(!size || fwrite(packet,1,size,out)!=size) return 3;
    }
    return fclose(out)!=0;
}
'''

# Independent Q7 predictor for nominal 16/32/64 luma blocks; every 4:2:0
# coded plane span is >=8 or the case is flagged as an 8x8 diagnostic.
SMALL_Q7 = (
    (0,128,0,0),(-4,126,8,-2),(-8,122,18,-4),(-10,116,28,-6),
    (-12,110,38,-8),(-12,102,48,-10),(-14,94,58,-10),(-12,84,66,-10),
    (-12,76,76,-12),(-10,66,84,-12),(-10,58,94,-14),(-10,48,102,-12),
    (-8,38,110,-12),(-6,28,116,-10),(-4,18,122,-8),(-2,8,126,-4),
)


def pixels(refs, width, height, leaves):
    from array import array
    from sys import byteorder
    refs = [array('H',src) for src in refs]
    if byteorder != 'little':
        for r in refs:
            r.byteswap()
    out = array('H',[0])*len(refs[0])
    offset = 0
    for scale in (1,2,2):
        pw,ph = width//scale,height//scale
        for bx,by,bw,bh,r,mx,my,_,_ in leaves:
            x,y,w,h = bx//scale,by//scale,bw//scale,bh//scale
            dx,fx = divmod(mx*(2//scale),16)
            dy,fy = divmod(my*(2//scale),16)
            def taps(span, phase):
                c,anchor = (SMALL_Q7[phase],1) if span<=4 else (m68_mvp_probe.SHARP[phase],3)
                return [(i-anchor,v) for i,v in enumerate(c) if v]
            hx = taps(w,fx)
            vy = taps(h,fy)
            ref = refs[r]
            needed = {min(ph-1,max(0,j+dy+k)) for j in range(y,y+h) for k,_ in vy}
            xi = [[(min(pw-1,max(0,i+dx+k)),a) for k,a in hx] for i in range(x,x+w)]
            hori = {j:[(sum(ref[offset+j*pw+ii]*a for ii,a in coords)+4)//8 for coords in xi] for j in needed}
            for j in range(y,y+h):
                rows = [(hori[min(ph-1,max(0,j+dy+k))],a) for k,a in vy]
                for i in range(w):
                    value = (sum(row[i]*a for row,a in rows)+1024)//2048
                    out[offset+j*pw+x+i] = max(0,min(1023,value))
        offset += pw*ph
    if byteorder != 'little':
        out.byteswap()
    return out.tobytes()


def cases(small):
    # name, geometry, last, ref distances, seed, adaptive, rank policy, plans
    yield 'coarse-control',128,64,9,(2,3),4,1,2,[0,1]
    yield 'fine-zero-control',64,64,9,(2,3),2,1,1,[2]
    for seed in (1,2,3,9,17):
        yield f'fine-uniform-{seed}',64,64,9,(2,3),seed,1,0,[2]
    for seed in (1,3,4,8,17):
        yield f'fine-mixed-{seed}',128,128,9,(1,3),seed,1,0,[14,0,1,40]
    yield 'fine-mixed-static',128,128,10,(1,4),42,0,2,[0,14,40,1]
    yield 'fine-partial',96,112,11,(1,3),40,1,2,[14,0,0,0]
    yield 'fine-wrap-257',128,64,257,(1,3),11,1,2,[0,14]
    for distance in range(2,9):
        yield f'fine-distance-{distance}',128,128,10,(1,distance),9+distance,1,2,[14,40,1,2]
    if small:
        yield 'small-partial',88,88,11,(1,3),40,1,2,[14,0,0,0]
        for seed in (1,2,3,6,9):
            yield f'small-outer-left-{seed}',64,64,9,(2,3),seed,1,3,[3]
        yield 'small-mixed',128,128,9,(1,3),42,1,2,[0,2,3,14]


def layout_check(leaves,width,height):
    grid = bytearray((width//4)*(height//4))
    for x,y,w,h,rank,mvx,mvy,px,py in leaves:
        assert 0<=x<x+w<=width and 0<=y<y+h<=height and w==h and w in (8,16,32,64)
        assert (mvx-px)%2==(mvy-py)%2==0 and rank in (0,1)
        for j in range(y//4,(y+h)//4):
            for i in range(x//4,(x+w)//4):
                k=j*(width//4)+i
                assert grid[k]==0
                grid[k]=1
    assert all(grid)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--build',type=Path,default=Path('artifacts/m69-inter/reuse-build'))
    ap.add_argument('--avmdec',type=Path,default=Path('../AVM-AV2-TEST/tools/bin/avmdec.exe'))
    ap.add_argument('--vcvars',type=Path,default=VCVARS)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--small',action='store_true',help='also relax 8x8 gate for explicit nonproduction diagnostics')
    ap.add_argument('--drop-outer-left',action='store_true',help='negative control: discard both x-3 samples')
    ap.add_argument('--limit',type=int,default=0,help='restrict to first N cases')
    ap.add_argument('--case',help='substring filter for an existing fixture')
    args=ap.parse_args()
    out=args.out.resolve(); out.mkdir(parents=True)
    root=Path.cwd()
    report={'status':'RUNNING','cases':[],'decoder_sha256':sha(args.avmdec.read_bytes()),'commands':[],
            'allow_8x8':args.small,'drop_outer_left':args.drop_outer_left}
    assert report['decoder_sha256']==FIXED, 'wrong fixed AVM decoder'
    manifest=out/'result.json'
    def save():
        manifest.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    def run(cmd,cwd,name):
        report['commands'].append([str(a) for a in cmd])
        with (cwd/f'{name}.log').open('wb') as log:
            proc=subprocess.run(cmd,cwd=cwd,stdout=log,stderr=subprocess.STDOUT,timeout=120)
        return proc.returncode
    save()
    driver=out/'driver.c'; driver.write_text(DRIVER,encoding='utf-8')
    src=root/'Source/Lib/EntropyCoding/motion_syntax.c'
    motion=out/'motion-gate-only.c'
    text=src.read_text(encoding='utf-8')
    gate='(b->w != 32u && b->w != 64u)'
    assert text.count(gate)==1
    text=text.replace(gate,'(' + ('b->w != 8u && ' if args.small else '') + 'b->w != 16u && b->w != 32u && b->w != 64u)')
    if args.drop_outer_left:
        a='    int32_t px = 0, py = 0;'
        assert text.count(a)==1
        text=text.replace(a,'    candidates[7] = candidates[8] = NULL;\n'+a)
    motion.write_text(text,encoding='utf-8')
    report['source_sha256']=sha(src.read_bytes()); report['override_sha256']=sha(motion.read_bytes())
    row=sorted((args.build.resolve(strict=True)/'lib').glob('svt_av2*.lib'))
    assert row
    report['archives']={str(p):sha(p.read_bytes()) for p in row}
    includes=[root/'include',*[root/'Source/Lib'/s for s in ('Common','EntropyCoding','Bitstream','Prediction','Transform','Quantization','Reconstruction')]]
    exe=out/'probe.exe'; cmd=out/'compile.cmd'
    cmd.write_text(f'@call "{args.vcvars}"\n@if errorlevel 1 exit /b %errorlevel%\n@'+subprocess.list2cmdline(
        ['cl.exe','/nologo','/O2','/MD','/WX','/W4','/utf-8','/std:c11',*[f'/I{p}' for p in includes],
         str(driver),str(motion),f'/Fe:{exe}','/link',*[str(x) for x in row]])+'\n@exit /b %errorlevel%\n',encoding='ascii')
    if run([os.environ.get('COMSPEC','cmd.exe'),'/d','/c',cmd],out,'compile'):
        report['status']='FAIL_BUILD'; save(); return 1
    selected=[c for c in cases(args.small) if args.case is None or args.case in c[0]]
    for name,w,h,last,ds,seed,adaptive,ranks,plans in selected[:args.limit or None]:
        here=out/name; here.mkdir()
        fixture=here/'design.txt'; fixture.write_text(f'{w} {h} {last} {ds[0]} {ds[1]} {seed} {adaptive} {ranks}\n'+' '.join(map(str,plans))+'\n',encoding='ascii')
        obu=here/'stream.obu'; dec=here/'decoded.yuv'
        entry=dict(case=name,width=w,height=h,last=last,distances=ds,seed=seed,adaptive=adaptive,rank_policy=ranks,plans=plans)
        report['cases'].append(entry)
        try:
            if run([exe,fixture,obu],here,'encode'):
                entry['status']='ENCODER_REJECTED'; continue
            leaves=[tuple(map(int,s.split()[1:])) for s in (here/'encode.log').read_text().splitlines() if s.startswith('leaf ')]
            layout_check(leaves,w,h)
            entry.update(leaves=leaves,odd_count=sum(bool((r[5]|r[6])&1) for r in leaves),
                         odd_fine_count=sum(r[2]==16 and bool((r[5]|r[6])&1) for r in leaves),stream_sha256=sha(obu.read_bytes()))
            frames=frame_sizes(obu.read_bytes(),(w,h,10))
            assert len(frames)==last+1 and frames[-1]['reference_display_indices']==[last-d for d in ds]
            if run([args.avmdec.resolve(),'--rawvideo','--summary','--output-bit-depth=10','-o',dec,obu],here,'fixed'):
                entry['status']='FIXED_REJECTED'; continue
            raw=dec.read_bytes(); n=w*h*3
            assert len(raw)==n*(last+1)
            refs=[raw[(last-d)*n:(last-d+1)*n] for d in ds]
            assert refs[0]!=refs[1]
            want=pixels(refs,w,h,leaves); got=raw[-n:]
            (here/'expected.yuv').write_bytes(want)
            entry.update(status='PASS_EXACT' if want==got else 'PIXEL_MISMATCH',reference_sha256=list(map(sha,refs)),
                         expected_sha256=sha(want),decoded_sha256=sha(got),
                         first_difference=first_difference(want,got,w,h,10,1))
        except (ValueError,OSError,AssertionError,subprocess.SubprocessError) as exc:
            entry.update(status='FAIL_CHECK',error=repr(exc))
        finally:
            print(name,entry.get('status'),entry.get('odd_fine_count'),entry.get('first_difference'),flush=True)
            save()
    report['status']='PASS_GATE_ONLY' if report['cases'] and all(c['status']=='PASS_EXACT' for c in report['cases']) else 'FAIL_GATE_ONLY'
    save()
    return int(report['status']!='PASS_GATE_ONLY')


if __name__=='__main__':
    raise SystemExit(main())
