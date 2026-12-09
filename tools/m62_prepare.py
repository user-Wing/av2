"""Freeze full-search chroma-budget experiments without changing production defaults."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

from m61_screen import sha, save

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / 'artifacts/m62-2d-size-20261106'


def main():
    OUT.mkdir(exist_ok=False)
    paths = subprocess.check_output(['git', 'ls-files'], cwd=REPO, text=True).splitlines()
    source = OUT / 'source'
    for name in paths:
        original = REPO / name
        if original.is_file():
            target = source / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original, target)
    cmake = source / 'CMakeLists.txt'
    text = cmake.read_text(encoding='utf-8')
    # IPO must be set before targets are created.
    text = text.replace('enable_testing()', 'set(CMAKE_INTERPROCEDURAL_OPTIMIZATION ON)\n'
                        'add_compile_definitions(M62_CHROMA_WEIGHT=${M62_CHROMA_WEIGHT})\n'
                        'enable_testing()')
    cmake.write_text(text, encoding='utf-8')
    rd = source / 'Source/Lib/Encoder/rd_frame.c'
    original = rd.read_text(encoding='utf-8')
    old = 'chroma_format == SVT_AV2_CHROMA_420 ? 4u : 1u'
    assert original.count(old) == 2
    modified = original.replace(old, 'chroma_format == SVT_AV2_CHROMA_420 ? M62_CHROMA_WEIGHT : 1u', 1)
    modified = modified.replace(
        'plane == 0u || work->source->chroma_format == SVT_AV2_CHROMA_420 ? 4u : 1u',
        'plane == 0u ? 4u : work->source->chroma_format == SVT_AV2_CHROMA_420 ? M62_CHROMA_WEIGHT : 1u')
    assert modified != original
    rd.write_text(modified, encoding='utf-8')
    test = source / 'tests/unit/test_m6_rd.c'
    test_text = test.read_text(encoding='utf-8')
    test_text = test_text.replace(
        'SVT_TEST_CHECK_EQ_INT(svt_av2_rd_distortion(sse444, 10u, SVT_AV2_CHROMA_444),\n'
        '        svt_av2_rd_distortion(sse420, 10u, SVT_AV2_CHROMA_420));',
        'SVT_TEST_CHECK_EQ_INT(svt_av2_rd_distortion(sse420, 10u, SVT_AV2_CHROMA_420),\n'
        '        (4u*sse420[0] + M62_CHROMA_WEIGHT*(sse420[1]+sse420[2]) + 8u)/16u);')
    test_text = test_text.replace('p == 0u || scale == 2u ? 4u : 1u',
                                  'p == 0u ? 4u : scale == 2u ? M62_CHROMA_WEIGHT : 1u')
    test.write_text(test_text, encoding='utf-8')
    save(OUT / 'identity.json', dict(
        head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip(),
        working_inputs={p: sha(REPO/p) for p in paths if (REPO/p).is_file()},
        frozen_source={str(p.relative_to(source)): sha(p) for p in source.rglob('*') if p.is_file()},
        variants={'baseline': 4, 'uv2': 2, 'uv1': 1},
        scope='Full still profile. IPO only for implementation speed; verify baseline stream identity.',
        target='1080p/2160p 2D: V1 93-97, bytes/AOM approximately 0.90; speed phase follows size acceptance.',
        reference='AVM av2/encoder/tune_vmaf.c spatial RD allocation; this probe changes chroma distortion only, not its local VMAF estimator.',
        runner_sha256=sha(REPO/'tools/m62_size_probe.py')))
    shutil.copyfile(REPO/'tools/m62_size_probe.py', OUT/'runner.py')
    cmake_dir = Path(r'C:/Program Files (x86)/Microsoft Visual Studio/2022/BuildTools/Common7/IDE/CommonExtensions/Microsoft/CMake')
    commands = ['@echo off', 'call "C:\\Program Files (x86)\\Microsoft Visual Studio\\2022\\BuildTools\\VC\\Auxiliary\\Build\\vcvars64.bat"', 'if errorlevel 1 exit /b 1']
    for name, weight in [('baseline', 4), ('uv2', 2), ('uv1', 1)]:
        build = OUT / ('build-' + name)
        commands.extend([
            f'"{cmake_dir}/CMake/bin/cmake.exe" -S "{source}" -B "{build}" -G Ninja -DCMAKE_MAKE_PROGRAM="{cmake_dir}/Ninja/ninja.exe" -DCMAKE_BUILD_TYPE=Release -DSVT_AV2_STILL_PROFILE=ON -DSVT_AV2_WARNINGS_AS_ERRORS=ON -DM62_CHROMA_WEIGHT={weight}',
            'if errorlevel 1 exit /b 1',
            f'"{cmake_dir}/CMake/bin/cmake.exe" --build "{build}" --parallel 6',
            'if errorlevel 1 exit /b 1',
            f'"{cmake_dir}/CMake/bin/ctest.exe" --test-dir "{build}" --output-on-failure -R "test_still_picture|test_intra_mixed8|test_intra_fine16|test_m6_rd_rdoq"',
            'if errorlevel 1 exit /b 1'])
    (OUT/'build.cmd').write_text('\n'.join(commands)+'\n', encoding='utf-8')
    print(OUT)


if __name__ == '__main__':
    main()
