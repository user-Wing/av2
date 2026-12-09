"""Isolated spatial-RD experiment inspired by AVM tune_vmaf.c."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

REPO = Path(r'C:/Private/ffmpeg-native/deps-full/AV2/svt-av2')
sys.path.insert(0, str(REPO/'tools'))
import m61_screen as m

OUT = REPO/'artifacts/m62-spatial-20261107'
OLD = REPO/'artifacts/m62-2d-size-20261106'
CM = Path(r'C:/Program Files (x86)/Microsoft Visual Studio/2022/BuildTools/Common7/IDE/CommonExtensions/Microsoft/CMake')


def prepare():
    OUT.mkdir(exist_ok=False)
    shutil.copytree(OLD/'source', OUT/'source')
    rd = OUT/'source/Source/Lib/Encoder/rd_frame.c'
    text = rd.read_text(encoding='utf-8')
    text = text.replace('#include <stdlib.h>', '#include <stdio.h>\n#include <stdlib.h>')
    start = '    if (error == SVT_AV2_ERROR_NONE)\n        for (size_t sb = 0u; sb < output->decision_count; ++sb) {\n            error = encode_sb(work, sb);'
    assert text.count(start) == 1
    replacement = '''    /* Private single-frame experiment: one bounded Q8 scale per SB. */
    const uint64_t base_lambda = work->stats.lambda_q8;
    uint16_t* spatial_scale = NULL;
    const char* map_path = getenv("SVT_AV2_M62_MAP");
    if (error == SVT_AV2_ERROR_NONE && map_path != NULL) {
        FILE* map = fopen(map_path, "rb");
        spatial_scale = (uint16_t*)calloc(output->decision_count, sizeof(*spatial_scale));
        if (map == NULL || spatial_scale == NULL) error = SVT_AV2_ERROR_INVALID_PARAMETER;
        else if (fread(spatial_scale, sizeof(*spatial_scale), output->decision_count, map) != output->decision_count ||
            fgetc(map) != EOF) error = SVT_AV2_ERROR_INVALID_PARAMETER;
        if (map != NULL) fclose(map);
        if (error == SVT_AV2_ERROR_NONE)
            for (size_t i = 0u; i < output->decision_count; ++i)
                if (spatial_scale[i] < 128u || spatial_scale[i] > 512u) error = SVT_AV2_ERROR_INVALID_PARAMETER;
    }
    if (error == SVT_AV2_ERROR_NONE)
        for (size_t sb = 0u; sb < output->decision_count; ++sb) {
            work->stats.lambda_q8 = spatial_scale == NULL ? base_lambda :
                (base_lambda * spatial_scale[sb] + 128u) / 256u;
            if (work->stats.lambda_q8 == 0u) work->stats.lambda_q8 = 1u;
            error = encode_sb(work, sb);'''
    text = text.replace(start, replacement)
    text = text.replace('    if (error == SVT_AV2_ERROR_NONE && stats != NULL) *stats = work->stats;',
        '    work->stats.lambda_q8 = base_lambda;\n    free(spatial_scale);\n'
        '    if (error == SVT_AV2_ERROR_NONE && stats != NULL) *stats = work->stats;')
    rd.write_text(text, encoding='utf-8')
    shutil.copyfile(__file__, OUT/'runner.py')
    m.save(OUT/'identity.json', dict(runner_sha256=m.sha(__file__),
        source={str(p.relative_to(OUT/'source')):m.sha(p) for p in (OUT/'source').rglob('*') if p.is_file()},
        parent_identity_sha256=m.sha(OLD/'identity.json'), map_estimator='Half-size box resize, separable AVM Gaussian coefficients, measured V1 self-score, AVM fitted weight curve, geometric normalization and [0.5,2] bound. Not a bit-exact AVM port.',
        scope='Development 2D-01 frames only; full search and chroma weight4; native final scoring; no promotion without curves and QC.'))
    build = OUT/'build'
    commands = ['@echo off', 'call "C:\\Program Files (x86)\\Microsoft Visual Studio\\2022\\BuildTools\\VC\\Auxiliary\\Build\\vcvars64.bat"',
        f'"{CM}/CMake/bin/cmake.exe" -S "{OUT}/source" -B "{build}" -G Ninja -DCMAKE_MAKE_PROGRAM="{CM}/Ninja/ninja.exe" -DCMAKE_BUILD_TYPE=Release -DSVT_AV2_STILL_PROFILE=ON -DSVT_AV2_WARNINGS_AS_ERRORS=ON -DM62_CHROMA_WEIGHT=4', 'if errorlevel 1 exit /b 1',
        f'"{CM}/CMake/bin/cmake.exe" --build "{build}" --parallel 6 --target SvtAv2EncApp test_still_picture test_intra_mixed8 test_intra_fine16 test_m6_rd', 'if errorlevel 1 exit /b 1',
        f'"{CM}/CMake/bin/ctest.exe" --test-dir "{build}" --output-on-failure -R "^(test_still_picture|test_intra_mixed8|test_intra_fine16|test_m6_rd_rdoq)$"', 'exit /b %errorlevel%']
    (OUT/'build.cmd').write_text('\n'.join(commands)+'\n', encoding='utf-8')


def state(phase, **values):
    m.save(OUT/'status.json', dict(status=phase, pid=os.getpid(), updated_unix=time.time(), speed_phase_started=False, **values))


def spatial_map(source, proto):
    import numpy as np
    from scipy.ndimage import convolve1d
    w,h,payload = m.read_y4m(source)
    arrays = np.frombuffer(payload, dtype='<u2')
    planes = [arrays[:w*h].reshape(h,w), arrays[w*h:w*h*5//4].reshape(h//2,w//2), arrays[w*h*5//4:].reshape(h//2,w//2)]
    def half(p):
        return ((p[::2,::2].astype(np.uint32)+p[1::2,::2]+p[::2,1::2]+p[1::2,1::2]+2)//4).astype('<u2')
    small = [half(p) for p in planes]
    y = small[0]; sh,sw = y.shape
    kernel = np.array([8,30,52,30,8], dtype=np.float64)/128
    blurred = np.clip(np.rint(convolve1d(convolve1d(y.astype(float), kernel, axis=1, mode='nearest'),kernel,axis=0,mode='nearest')),0,1023).astype('<u2')
    directory = OUT/'maps-unclipped'/source.stem;directory.mkdir(parents=True, exist_ok=True)
    models = proto['models']['1080' if w==1920 else '2160']
    shutil.copyfile(models['v1']['path'], directory/'v1.json')
    reference = b''.join(p.tobytes() for p in small)
    chroma = b''.join(p.tobytes() for p in small[1:])
    locations = [(by,bx) for by in range(0,sh,32) for bx in range(0,sw,32)]
    rows = []
    for begin in range(0,len(locations),16):
        batch = locations[begin:begin+16];errors=[]
        with (directory/'reference.yuv').open('wb') as rf, (directory/'perturbed.yuv').open('wb') as df:
            rf.write(reference);df.write(reference)  # model-specific self-score
            for by,bx in batch:
                changed=y.copy();changed[by:by+32,bx:bx+32]=blurred[by:by+32,bx:bx+32]
                diff=y[by:by+32,bx:bx+32].astype(float)-changed[by:by+32,bx:bx+32]
                errors.append(float(np.sum(diff*diff))/(sw*sh))
                rf.write(reference);df.write(changed.tobytes()+chroma)
        cmd=[proto['tools']['scorer']['path'],'--reference','reference.yuv','--distorted','perturbed.yuv','--width',str(sw),'--height',str(sh),'--pixel_format','420','--bitdepth','10','--model','path=v1.json:name=v1:disable_clip=true','--threads','1','--json','--output',f'metrics-{begin}.json']
        with (directory/f'score-{begin}.log').open('wb') as log:subprocess.run(cmd,cwd=directory,stdout=log,stderr=log,check=True,timeout=600)
        scores=json.loads((directory/f'metrics-{begin}.json').read_text(encoding='utf-8'))['frames'];assert len(scores)==len(batch)+1
        own=scores[0]['metrics']['v1']
        for (by,bx),error,score in zip(batch,errors,scores[1:]):
            dv=own-score['metrics']['v1'];eps=.01/len(locations)
            ratio=1. if dv<eps or error<eps else error/dv
            weight=6*(1-np.exp(-.05*ratio))+.8
            rows.append(dict(y=by,x=bx,mse=error,v1_delta=dv,weight=float(weight)))
        state('BUILDING_SPATIAL_MAP',source=source.name,completed=len(rows),total=len(locations))
    weights=np.array([r['weight'] for r in rows]);weights/=np.exp(np.mean(np.log(weights)))
    m.save(directory/'sensitivity.json',dict(rows=rows,score_option='disable_clip=true for map estimation only'))
    assert np.ptp(weights)>1e-5, 'No measurable spatial sensitivity; redundant encodes rejected'
    result={}
    for name,power in [('mild',.5),('full',1.)]:
        values=np.rint(np.clip(weights**power,.5,2)*256).astype('<u2');path=directory/(name+'.bin');path.write_bytes(values.tobytes());result[name]=dict(path=str(path),sha256=m.sha(path),minimum=int(values.min()),maximum=int(values.max()))
    m.save(directory/'map.json',dict(source_sha256=m.sha(source),dimensions=[w,h],model=models['v1'],rows=rows,maps=result))
    for name in ['reference.yuv','perturbed.yuv']:(directory/name).unlink()
    return result


def run():
    sys.path.insert(0,str(OLD/'python-deps'))
    identity=json.loads((OUT/'identity.json').read_text(encoding='utf-8'));assert m.sha(__file__)==identity['runner_sha256']
    for name,digest in identity['source'].items():assert m.sha(OUT/'source'/name)==digest
    os.environ.pop('SVT_AV2_M62_MAP',None)
    validated=OUT/'build-validated.json'
    if validated.exists():
        previous=json.loads(validated.read_text(encoding='utf-8'))
        assert previous['source']==identity['source']
        assert previous['encoder_sha256']==m.sha(OUT/'build/bin/SvtAv2EncApp.exe')
    else:
        state('BUILDING')
        with (OUT/'build.log').open('wb') as log:subprocess.run(['cmd','/c',str(OUT/'build.cmd')],stdout=log,stderr=log,check=True)
        m.save(validated,dict(encoder_sha256=m.sha(OUT/'build/bin/SvtAv2EncApp.exe'),source=identity['source'],ctest='PASS; see build.log'))
    proto=json.loads((REPO/'tests/r13/protocol.json').read_text(encoding='utf-8'))
    for p in proto['tools'].values():assert m.sha(p['path'])==p['sha256']
    for group in proto['models'].values():
        for p in group.values():assert m.sha(p['path'])==p['sha256']
    encoder=OUT/'build/bin/SvtAv2EncApp.exe'
    # Exact control on a real crop; nonuniform-map path must also independently decode.
    smoke=[];crop=REPO/'artifacts/rect10x-20261031/crop64.y4m'
    for name,program,scale in [('old',OLD/'build-baseline/bin/SvtAv2EncApp.exe',None),('off',encoder,None),('unit',encoder,256),('scaled',encoder,384)]:
        d=OUT/'smoke'/name;d.mkdir(parents=True,exist_ok=True);env=os.environ.copy()
        if scale is not None:(d/'map.bin').write_bytes(scale.to_bytes(2,'little'));env['SVT_AV2_M62_MAP']=str(d/'map.bin')
        _,_,cmd=m.encoder_command(program,crop,d/'stream.obu',100,'animation','animation',1920,1080,d/'internal.yuv')
        with (d/'encode.log').open('wb') as log:subprocess.run(cmd,env=env,stdout=log,stderr=log,check=True,timeout=600)
        cmd=[proto['tools']['avmdec']['path'],'--rawvideo','--output-bit-depth=10','-o',str(d/'decoded.yuv'),str(d/'stream.obu')]
        with (d/'decode.log').open('wb') as log:subprocess.run(cmd,stdout=log,stderr=log,check=True)
        assert (d/'decoded.yuv').stat().st_size==64*64*3;assert m.sha(d/'decoded.yuv')==m.sha(d/'internal.yuv')
        smoke.append(dict(name=name,stream=m.sha(d/'stream.obu'),recon=m.sha(d/'decoded.yuv')))
    assert smoke[0]['stream']==smoke[1]['stream']==smoke[2]['stream'];assert smoke[0]['recon']==smoke[1]['recon']==smoke[2]['recon']
    m.save(OUT/'smoke.json',smoke)
    manifest={v['file']:v for v in json.loads((REPO/'tests/Sources/Intra/manifest.json').read_text(encoding='utf-8'))}
    rows=[]
    for resolution in ['1080p','2160p']:
        source=REPO/f'tests/Sources/Intra/{resolution}-2D-01.y4m';assert m.sha(source)==manifest[source.name]['sha256']
        maps=spatial_map(source,proto);w,h,_=m.read_y4m(source)
        for variant,q in [('off',100),('mild',100),('full',100),('full',96)]:
            key=f'{resolution}-{variant}-q{q}-r2';state('ENCODING_SIZE_PILOTS',current=key,completed=len(rows),total=8)
            if variant=='off':os.environ.pop('SVT_AV2_M62_MAP',None)
            else:assert m.sha(maps[variant]['path'])==maps[variant]['sha256'];os.environ['SVT_AV2_M62_MAP']=maps[variant]['path']
            config=dict(programs={**proto['tools'],'baseline':dict(path=str(encoder),sha256=m.sha(encoder))},models=proto['models'],aom_flags=proto['aom_flags'])
            job=dict(id=key,profile='baseline',q=q,source=dict(path=str(source),sha256=m.sha(source),width=w,height=h,content='animation',group=resolution+'-2D'))
            binding=OUT/'points'/key;binding.mkdir(parents=True);m.save(binding/'map-binding.json',maps.get(variant,{'map':None}))
            result=m.execute(job,config,OUT);rows.append(result);m.save(OUT/'summary.json',rows)
            assert result['status']=='PASS_FIXED_DECODE_SCORED',key
            if resolution=='1080p' and variant=='off':
                anchor=json.loads((OLD/'points/1080p-baseline-q100/result.json').read_text(encoding='utf-8'));assert result['stream_sha256']==anchor['stream_sha256'];assert result['decoded_sha256']==anchor['decoded_sha256']
    state('PILOTS_COMPLETE_REVIEW_REQUIRED',completed=len(rows),total=8,size_target_met=False)


if __name__=='__main__':
    if sys.argv[1:] == ['--prepare']:prepare()
    else:
        try:run()
        except Exception as error:
            state('FAILED_REVIEW_REQUIRED',error=str(error),error_type=type(error).__name__);raise
