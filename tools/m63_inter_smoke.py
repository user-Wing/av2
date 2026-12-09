#!/usr/bin/env python3
"""Decoder-exact fixed half-pel integration gate; not a quality benchmark."""
import argparse
from array import array
import json
from pathlib import Path
import re
import subprocess
import sys
import time

from compare_recon import file_sha256, frame_size, plane_layout
from m4_stream import obus

CASES = (("p420-8-fixed", 64, 64, 8, "420", "fixed"),
         ("p420-10-adaptive-edge", 128, 72, 10, "420", "adaptive"),
         ("p444-10-adaptive", 128, 64, 10, "444", "adaptive"))
MOVES = ((1, -1), (-1, 1), (3, 0), (-1, -3))
QUARTER_MOVES = ((3, 1), (-3, 3), (5, -3), (-3, -1))


def generate(path, w, h, depth, chroma, frames, *, quarter=False):
    """Successive fractional shifts, with clipping and non-flat chroma."""
    token = "420jpeg" if depth == 8 else f"{chroma}p10"
    planes = []
    for p, (_, pw, ph) in enumerate(plane_layout(w, h, chroma)):
        planes.append([(((x*179 + y*127 + p*131) ^ (x*x*27 + y*y*71 + x*y*17)) & 223)
                       << (depth-8) for y in range(ph) for x in range(pw)])
    with path.open("xb") as f:
        f.write(f"YUV4MPEG2 W{w} H{h} F24000:1001 Ip C{token}\n".encode("ascii"))
        for frame in range(frames):
            f.write(b"FRAME\n")
            for p, (_, pw, ph) in enumerate(plane_layout(w, h, chroma)):
                if frame:
                    moves = QUARTER_MOVES if quarter else MOVES
                    dx, dy = moves[(frame - 1) % len(moves)]
                    k = (4 if p and chroma == "420" else 2) * (2 if quarter else 1)
                    qx, fx = divmod(dx, k)
                    qy, fy = divmod(dy, k)
                    old = planes[p]
                    def at(x, y):
                        return old[min(max(y, 0), ph-1)*pw + min(max(x, 0), pw-1)]
                    planes[p] = [((k-fx)*(k-fy)*at(x+qx, y+qy) + fx*(k-fy)*at(x+qx+1, y+qy) +
                                  (k-fx)*fy*at(x+qx, y+qy+1) + fx*fy*at(x+qx+1, y+qy+1) + k*k//2)//(k*k)
                                 for y in range(ph) for x in range(pw)]
                if depth == 8:
                    f.write(bytes(planes[p]))
                else:
                    words = array("H", planes[p])
                    if sys.byteorder != "little":
                        words.byteswap()
                    f.write(words.tobytes())


def run(cmd, log, records, timeout):
    cmd = [str(a) for a in cmd]
    errlog = log.with_suffix(".stderr.log")
    start = time.perf_counter()
    rec = {"command": cmd, "log": str(log), "stderr": str(errlog)}
    records.append(rec)
    with log.open("xb") as f, errlog.open("xb") as err:
        try:
            rec["exit"] = subprocess.run(cmd, stdout=f, stderr=err, timeout=timeout).returncode
        finally:
            rec["wall_seconds_diagnostic"] = time.perf_counter() - start
    if rec["exit"] != 0:
        raise RuntimeError(f"unexpected exit {rec['exit']}: {log}, {errlog}")
    return log.read_text(encoding="utf-8", errors="replace")


def checked_encode(d, app, avm, args, expected_bytes, records, timeout, profile="half", ref_period=1):
    d.mkdir()
    stream, own, decoded = (d / n for n in ("stream.obu", "internal.yuv", "avm.yuv"))
    text = run([app, *args, "--output", stream, "--export-recon", own], d / "encode.log", records, timeout)
    internal_hash = file_sha256(own)
    run([avm, "--rawvideo", "--summary", "-o", decoded, stream], d / "decode.log", records, timeout)
    decoded_hash = file_sha256(decoded)
    result = dict(bytes=stream.stat().st_size, stream_sha256=file_sha256(stream),
                  internal_sha256=internal_hash, avm_sha256=decoded_hash, internal_bytes=own.stat().st_size,
                  avm_bytes=decoded.stat().st_size, half=[dict(frame=int(i), trials=int(t), accepts=int(a))
                  for i, t, a in re.findall(rf"^{profile} frame=(\d+) trials=(\d+) accepts=(\d+)", text, re.M)])
    result["exact"] = bool(result["bytes"] and result["internal_bytes"] == result["avm_bytes"] == expected_bytes
                           and internal_hash == decoded_hash)
    from hashlib import sha256
    payload = stream.read_bytes()
    delimiters = [offset for kind, _, offset in obus(payload) if kind == 2]
    if len(delimiters) < 2 or delimiters[0] != 0:
        raise RuntimeError(f"missing display boundary: {stream}")
    result["first_frame_sha256"] = sha256(payload[:delimiters[1]]).hexdigest()
    from m64_inter_breakdown import frame_sizes
    parsed = frame_sizes(payload)
    if len(parsed) != len(delimiters):
        raise ValueError("unexpected VCL count")
    for idx, frame in enumerate(parsed[1:], 1):
        if (frame["refresh_slot0"] != (idx % ref_period == 0) or
                frame["reference_display_index"] != (idx - 1) // ref_period * ref_period):
            raise ValueError(f"wrong reference slot at display index {idx}")
    result["refresh_count"] = sum(frame["refresh_slot0"] for frame in parsed[1:])
    if profile in ("sharp", "quarter") and any(
            frame["mv_half"] != (2 if profile == "quarter" else 1) or frame["interpolation"] != "sharp"
            for frame in parsed[1:]):
        raise ValueError("wrong SHARP profile in actual frame headers")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("baseline", "candidate", "avmdec", "out"):
        p.add_argument(f"--{n}", type=Path, required=True)
    p.add_argument("--timeout", type=int, default=180)
    p.add_argument("--wrap", action="store_true", help="also verify the 8-bit order hint wraps at frame 256")
    p.add_argument("--adapt", action="store_true", help="test both adaptive modes in addition to frozen-static A/B")
    p.add_argument("--motion-profile", choices=("half", "sharp", "quarter"), default="half")
    p.add_argument("--ref-period", type=int, choices=(1, 2, 4, 8), default=1)
    p.add_argument("--inter-skip", action="store_true")
    a = p.parse_args()
    d = a.out.resolve()
    d.mkdir(parents=True)
    apps = dict(baseline=a.baseline.resolve(strict=True), candidate=a.candidate.resolve(strict=True),
                avmdec=a.avmdec.resolve(strict=True))
    all_results = {"status": "RUNNING", "motion_profile": a.motion_profile, "ref_period": a.ref_period,
                   "inter_skip": a.inter_skip, "tools": {k: dict(path=str(v), sha256=file_sha256(v))
                                                  for k, v in apps.items()}, "cases": []}
    def save():
        (d / "smoke.json").write_text(json.dumps(all_results, indent=2) + "\n", encoding="utf-8")
    save()
    wrap = "p420-8-order-hint-wrap"
    cases = CASES + (((wrap, 16, 16, 8, "420", "fixed"),) if a.wrap else ())
    failed = False
    for name, w, h, bd, chroma, partition in cases:
        frames = 258 if name == wrap else len(MOVES) + 1
        case = d / name
        case.mkdir()
        source = case / "input.y4m"
        generate(source, w, h, bd, chroma, frames, quarter=a.motion_profile == "quarter")
        report = dict(name=name, frames=frames, source_sha256=file_sha256(source), commands=[], status="RUNNING")
        all_results["cases"].append(report)
        save()
        args = ["--input", source, "--frames", frames, "--threads", 1, "--pred-structure", "low-delay-p",
                "--rd-mode", "pruned", "--qp", 30, "--intra-select", "adaptive", "--partition-select", partition]
        size = frame_size(w, h, bd, chroma) * frames
        try:
            modes = [("base", apps["baseline"], "off", "off"), ("integer", apps["candidate"], "off", "off"),
                     ("half", apps["candidate"], a.motion_profile, "off")]
            if a.adapt:
                modes += [("integer-adapt", apps["candidate"], "off", "on"),
                          ("half-adapt", apps["candidate"], a.motion_profile, "on")]
            for label, exe, opt, entropy in modes:
                opts = args + ["--motion-opt", opt, "--entropy-adapt", entropy]
                period = a.ref_period if opt != "off" else 1
                if period != 1:
                    opts += ["--ref-period", period]
                if opt != "off" and a.inter_skip:
                    opts += ["--inter-skip", "rd"]
                report[label] = checked_encode(case / label, exe, apps["avmdec"], opts,
                                                size, report["commands"], a.timeout, opt, period)
                if not report[label]["exact"]:
                    raise RuntimeError(f"{label}: independent reconstruction differs")
            if report["base"]["stream_sha256"] != report["integer"]["stream_sha256"]:
                raise RuntimeError("integer mode is no longer bit-exact")
            comparisons = [("half", "integer")] + ([("half-adapt", "integer-adapt")] if a.adapt else [])
            for label, anchor in comparisons:
                half = report[label]["half"]
                if [row["frame"] for row in half] != list(range(frames)) or half[0]["trials"]:
                    raise RuntimeError(f"{label}: missing frame trace or the first frame ran half-pel")
                if name not in (wrap, "p420-8-fixed" if a.motion_profile == "quarter" else wrap) and not sum(
                        row["accepts"] for row in half):
                    raise RuntimeError(f"{label}: insufficient fractional-motion winner coverage")
                if report[anchor]["stream_sha256"] == report[label]["stream_sha256"]:
                    raise RuntimeError(f"{label}: half-pel mode did not change syntax")
                if report[anchor]["first_frame_sha256"] != report[label]["first_frame_sha256"]:
                    raise RuntimeError(f"{label}: first KEY differs from the same-CDF integer path")
            report["status"] = "PASS"
        except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as exc:
            report.update(status="FAIL", error=str(exc))
            failed = True
        finally:
            save()
        print(name, report["status"], flush=True)
    all_results["status"] = "FAIL" if failed else "PASS_DECODER_EXACT"
    save()
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
