#!/usr/bin/env python3
"""Retest two frozen video quality points, in alternating order, without recon export."""
import argparse
import ctypes
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import time

from m63_inter_point import file_sha


def checked(identity):
    path = Path(identity["path"]).resolve(strict=True)
    if file_sha(path) != identity["sha256"]:
        raise ValueError(f"changed artifact: {path}")
    return str(path)


def load_point(path):
    point = json.loads(path.read_text(encoding="utf-8"))
    if point["status"] != "PASS_FIXED_DECODE_SCORED" or (point["codec"] == "av2" and
            point["mode"] == "svt" and not point.get("decoder_exact")):
        raise ValueError(f"unvalidated quality point: {path}")
    if file_sha(path.with_name("stream.obu")) != point["stream_sha256"]:
        raise ValueError(f"quality stream changed: {path}")
    source = checked(point["source"])
    exe = checked(point["tools"]["encoder"])
    for dll in point.get("local_dlls", []):
        checked(dll)
    entry, = [c for c in point["commands"] if c["stage"] == "encode" and c["exit_code"] == 0]
    cmd = entry["command"][:]
    if (cmd[0], cmd[cmd.index("--input") + 1] if point["mode"] == "svt" else cmd[-1]) != (exe, source):
        raise ValueError(f"command and manifest identity differ: {path}")
    if point["mode"] == "svt":
        recon = cmd.index("--export-recon")
        del cmd[recon:recon+2]
    return point, cmd


def windows_times(proc=None):
    if os.name != "nt":
        return None
    # System time on Windows includes idle time in kernel time.
    from ctypes import wintypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    idle, krn, usr = (ctypes.c_ulonglong() for _ in range(3))
    if proc is None:
        if kernel.GetSystemTimes(ctypes.byref(idle), ctypes.byref(krn), ctypes.byref(usr)):
            return idle.value, krn.value + usr.value
    else:
        created, exited = ctypes.c_ulonglong(), ctypes.c_ulonglong()
        if kernel.GetProcessTimes(wintypes.HANDLE(proc._handle), ctypes.byref(created), ctypes.byref(exited),
                                  ctypes.byref(krn), ctypes.byref(usr)):
            return (krn.value + usr.value) / 10_000_000
    return None


def run_pair_point(point, cmd, folder, env, row, timeout):
    folder.mkdir()
    stream = folder / "stream.obu"
    opt = "--output" if point["mode"] == "svt" else "-o"
    cmd = cmd.copy()
    cmd[cmd.index(opt) + 1] = str(stream)
    row.update(command=cmd, cwd=str(folder), log=str(folder / "encode.log"))
    with (folder / "encode.log").open("xb") as log:
        system_start = windows_times()
        started = time.perf_counter()
        with subprocess.Popen(cmd, cwd=folder, env=env, stdout=log, stderr=subprocess.STDOUT) as proc:
            try:
                row["exit_code"] = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                row["timeout_seconds"] = timeout
                raise
            finally:
                row["wall_seconds"] = time.perf_counter() - started
                system_end = windows_times()
                row["process_cpu_seconds"] = windows_times(proc)
        if system_start is not None and system_end is not None and system_end[1] > system_start[1]:
            row["system_busy_fraction"] = 1 - (system_end[0] - system_start[0]) / (system_end[1] - system_start[1])
            if row["process_cpu_seconds"] is not None:
                row["other_busy_cpu_seconds_estimate"] = (system_end[1] - system_start[1] -
                    (system_end[0] - system_start[0])) / 10_000_000 - row["process_cpu_seconds"]
    if row["exit_code"]:
        raise RuntimeError(f"encode exit {row['exit_code']}: {row['log']}")
    row["stream_sha256"] = file_sha(stream)
    if row["stream_sha256"] != point["stream_sha256"] or stream.stat().st_size != point["bytes"]:
        raise ValueError(f"timed stream differs from the validated quality point: {stream}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for label in ("a", "b", "out"):
        p.add_argument(f"--{label}", type=Path, required=True)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--timeout", type=int, default=14400)
    p.add_argument("--allow-diagnostic", action="store_true", help="allow distant V1 for mechanism-only timing")
    p.add_argument("--allow-lookahead", action="store_true", help="allow a latency-unmatched AOM p0 comparison")
    for side in ('a', 'b'):
        p.add_argument(f'--exact-encoder-{side}', type=Path,
                       help='alternate SVT binary required to emit the same validated stream in every timed run')
        p.add_argument(f'--dct64-scope-{side}', choices=('off', 'key', 'p', 'all'), default='off',
                       help='M80 DCT64 experiment scope for this validated SVT point')
    args = p.parse_args()
    if args.rounds < 3 or args.timeout < 1:
        p.error("need at least three paired rounds and a positive timeout")
    root = args.out.resolve()
    root.mkdir(parents=True)
    report = {"status": "RUNNING", "steps": [], "rounds": args.rounds,
              "quality_points": {k: str(v.resolve()) for k, v in (("a", args.a), ("b", args.b))}}

    def save():
        tmp = root / "ab.tmp"
        tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(root / "ab.json")

    save()
    try:
        points = {side: load_point(path.resolve(strict=True)) for side, path in (("a", args.a), ("b", args.b))}
        a, b = (points[side][0] for side in ("a", "b"))
        overrides = {k: getattr(args, f'exact_encoder_{k}') for k in ('a', 'b')}
        if any(overrides.values()):
            if (not all(overrides.values()) or a['mode'] != 'svt' or b['mode'] != 'svt' or
                    a['stream_sha256'] != b['stream_sha256']):
                raise ValueError('exact alternates require both SVT binaries and identical validated stream SHA')
            report['exact_encoder_overrides'] = {}
            for side, path in overrides.items():
                exe = path.resolve(strict=True)
                points[side][1][0] = str(exe)
                report['exact_encoder_overrides'][side] = {'path': str(exe), 'sha256': file_sha(exe)}
        for key in ("input_sha256", "width", "height", "frames", "threads"):
            if a[key] != b[key]:
                raise ValueError(f"profile mismatch on {key}")
        different_latency = (a["mode"] == "aom") != (b["mode"] == "aom")
        if different_latency and not args.allow_lookahead:
            raise ValueError("default-lookahead points are not valid low-delay timing anchors")
        report["latency_scope"] = "MIXED_LATENCY" if different_latency else "SAME_LATENCY_PROFILE"
        for name in ("v1", "neg"):
            if a["models"][name]["sha256"] != b["models"][name]["sha256"]:
                raise ValueError(f"different {name} models")
        gap = abs(a["v1"] - b["v1"])
        close = gap <= 0.15 and 93 <= min(a["v1"], b["v1"]) <= max(a["v1"], b["v1"]) <= 97
        if not close and not args.allow_diagnostic:
            raise ValueError(f"not a close quality pair in 93–97 (V1 gap {gap:.4f}); no matched timing")
        report.update(scope="CLOSE_V1_PAIR" if close else "DIAGNOSTIC_ONLY", input_sha256=a["input_sha256"],
                      quality={s: {k: points[s][0][k] for k in ("mode", "v1", "neg", "bytes", "q", "stream_sha256")}
                               for s in points})
        trace_env = {"SVT_AV2_INTER_TRACE", "SVT_AV2_INTER_PIXEL_TRACE", "SVT_AV2_INTER_FINE_TRACE",
                     "SVT_AV2_ANCHOR_TRACE", "SVT_AV2_INTER_TAIL_TRACE", "SVT_AV2_INTER_COARSE_TRACE",
                     "SVT_AV2_CDF_INHERIT_TRACE", "SVT_AV2_INTER_NEAR_TRACE", "SVT_AV2_INTER_COARSE_RATE_TRACE"}
        trace_env.update(('SVT_AV2_INTRA_EOB_TRACE', 'SVT_AV2_INTRA_EOB', 'SVT_AV2_DCT64_MATCH'))
        env = {k: v for k, v in os.environ.items()
               if not k.upper().startswith("SVT_AV2_TEST_") and k.upper() not in trace_env}
        scopes = {s: getattr(args, f'dct64_scope_{s}') for s in ('a', 'b')}
        if any(scopes[s] != 'off' and points[s][0]['mode'] != 'svt' for s in scopes):
            raise ValueError('DCT64 scope applies only to an SVT point')
        report['dct64_scopes'] = scopes
        ratios = []
        cpu_ratios = []
        for run in range(-1, args.rounds):
            rows = {}
            for side in ("ab" if run == -1 or run % 2 == 0 else "ba"):
                row = dict(side=side, pair=run, warmup=run < 0)
                report["steps"].append(row)
                rows[side] = row
                save()
                run_pair_point(*points[side], root / f"{run+1:02d}-{side}",
                               dict(env, SVT_AV2_DCT64_MATCH=scopes[side]), row, args.timeout)
                save()
            if run >= 0:
                ratios.append(rows["b"]["wall_seconds"] / rows["a"]["wall_seconds"])
                cpu = [rows[side].get("process_cpu_seconds") for side in "ab"]
                if all(isinstance(c, (int, float)) and math.isfinite(c) and c > 0 for c in cpu):
                    cpu_ratios.append(cpu[1] / cpu[0])
        if not all(math.isfinite(r) and r > 0 for r in ratios):
            raise RuntimeError("invalid timing ratios")
        report.update(status="PASS_PAIRED_TIMES", ratios_b_over_a=ratios,
                      median_paired_ratio_b_over_a=statistics.median(ratios),
                      process_cpu_ratios_b_over_a=cpu_ratios,
                      median_process_cpu_ratio_b_over_a=(statistics.median(cpu_ratios)
                                                        if len(cpu_ratios) == args.rounds else None),
                      measurement_note="Review per-step load; process CPU is diagnostic and does not certify clock isolation. A close point is not curve acceptance.")
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError, KeyboardInterrupt) as exc:
        report.update(status="FAIL", error=str(exc) or type(exc).__name__)
    save()
    print(report["status"], report.get("median_paired_ratio_b_over_a", report.get("error", "")), flush=True)
    return 0 if report["status"] == "PASS_PAIRED_TIMES" else 1


if __name__ == "__main__":
    raise SystemExit(main())
