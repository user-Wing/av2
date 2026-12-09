#!/usr/bin/env python3
"""Score one native 10-bit 4:2:0 video point; elapsed times are diagnostic only.

Modes: svt (single-reference low-delay P), aom (historical AV1 p0 anchor),
aom-ld (latency-matched AV1 p0), avm (latency-matched AV2 reference p0).
Each invocation owns a new output directory. No input is resized or trimmed.
"""
import argparse
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time


AVMDEC_SHA = "110c7a30b2d429f1c75adb3340df149638929863eaaa241e3c3735f3e6b7c1ac"
AVMENC_SHA = "a9d2ae4fa5af7170d4bf56440098c5819ff2eccdd26a1553e8887fc6625fb97b"
CHUNK = 1024 * 1024


def file_sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def identity(path, expected=None):
    path = path.resolve(strict=True)
    if not path.is_file() or not path.stat().st_size:
        raise ValueError(f"not a nonempty file: {path}")
    actual = file_sha(path)
    if expected is not None and actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}; expected {expected}, got {actual}")
    return {"path": str(path), "sha256": actual}


def read_line(file, prefix):
    line = file.readline(8193)
    if not line or len(line) > 8192 or not line.endswith(b"\n"):
        raise ValueError(f"missing or malformed {prefix} header")
    try:
        fields = line[:-1].decode("ascii").split()
    except UnicodeDecodeError as exc:
        raise ValueError(f"non-ASCII {prefix} header") from exc
    if not fields or fields[0] != prefix:
        raise ValueError(f"expected {prefix} header")
    return line, fields[1:]


def unpack_y4m(source, reference, width, height, frames, expected_fps=None, expected_sha=None):
    """Strictly verify count and format, copying displayed frames in file order."""
    frame_bytes = width * height * 3  # 420, with tightly packed little-endian u16 samples
    y4m_sha = hashlib.sha256()
    raw_sha = hashlib.sha256()
    with source.open("rb") as src, reference.open("xb") as raw:
        header, fields = read_line(src, "YUV4MPEG2")
        y4m_sha.update(header)
        values = {}
        for token in fields:
            key = token[0]
            if key in "WHFCI":
                if key in values:
                    raise ValueError(f"duplicate Y4M field: {key}")
                values[key] = token[1:]
        if (values.get("W"), values.get("H")) != (str(width), str(height)):
            raise ValueError(f"Y4M does not match requested native geometry {width}x{height}")
        if values.get("C") != "420p10" or values.get("I") != "p":
            raise ValueError("Y4M must be explicitly progressive C420p10")
        try:
            num, den = (int(n) for n in values.get("F", "").split(":"))
            if num <= 0 or den <= 0:
                raise ValueError()
            fps = Fraction(num, den)
        except (ValueError, ZeroDivisionError) as exc:
            raise ValueError("missing/invalid Y4M frame rate") from exc
        if expected_fps is not None and fps != expected_fps:
            raise ValueError(f"Y4M rate {fps} does not match expected native rate {expected_fps}")
        for index in range(frames):
            marker, _ = read_line(src, "FRAME")
            y4m_sha.update(marker)
            remaining = frame_bytes
            while remaining:
                data = src.read(min(CHUNK, remaining))
                if not data:
                    raise ValueError(f"truncated Y4M payload at frame {index}")
                y4m_sha.update(data)
                raw_sha.update(data)
                raw.write(data)
                remaining -= len(data)
        if src.read(1):
            raise ValueError(f"Y4M has trailing data or more than {frames} frames")
    digest = y4m_sha.hexdigest()
    if expected_sha is not None and digest != expected_sha:
        raise ValueError(f"Y4M SHA-256 mismatch; expected {expected_sha}, got {digest}")
    return {"path": str(source), "sha256": digest, "reference_sha256": raw_sha.hexdigest(),
            "header": header.decode("ascii").rstrip("\r\n"), "width": width, "height": height,
            "fps": f"{num}/{den}", "frames": frames, "frame_bytes": frame_bytes,
            "bit_depth": 10, "pixel_format": "yuv420p10le"}


def encode_command(args, encoder, source, stream, internal):
    if args.mode == "svt":
        command = [encoder, "--input", source, "--output", stream, "--frames", args.frames,
                   "--export-recon", internal, "--qp", args.q, "--threads", args.threads,
                   "--pred-structure", "low-delay-p", "--intra-select", "adaptive",
                   "--partition-select", "adaptive", "--rd-mode", "pruned", "--deterministic",
                   "--motion-opt", args.motion_opt, "--preset", args.preset]
        if getattr(args, "entropy_adapt", None) == "on":
            command += ["--entropy-adapt", "on"]
        if getattr(args, "inter_skip", None) == "rd":
            command += ["--inter-skip", "rd"]
        if getattr(args, "ref_period", None) not in (None, 1):
            command += ["--ref-period", args.ref_period]
        if getattr(args, "key_qp", None) is not None:
            command += ["--key-qp", args.key_qp]
        if getattr(args, "anchor_qp", None) is not None:
            command += ["--anchor-qp", str(args.anchor_qp)]
        if getattr(args, "inter_fine", None) == "rd":
            command += ["--inter-fine", "rd"]
        if getattr(args, "dual_ref_period", None):
            command += ["--dual-ref-period", str(args.dual_ref_period), "--dual-ref-policy", args.dual_ref_policy or "auto"]
        if getattr(args, "dual_ref_cadence", None) == "adaptive":
            command += ["--dual-ref-cadence", "adaptive"]
        if getattr(args, "inter_near", None) == "rd":
            command += ["--inter-near", "rd"]
        if getattr(args, "inter_tail", None) == "rd":
            command += ["--inter-tail", "rd"]
        if getattr(args, "cdf_inherit", None) == "on":
            command += ["--cdf-inherit", "on"]
        return command
    if args.mode == "x264-ld":
        return [encoder, "-hide_banner", "-nostdin", "-loglevel", "error", "-n", "-i", source,
                "-frames:v", args.frames, "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p10le",
                "-preset", "veryslow", "-threads", args.threads, "-crf", args.q,
                "-x264-params", "bframes=0:rc-lookahead=0:sync-lookahead=0:keyint=240:min-keyint=240:scenecut=0",
                "-f", "h264", stream]
    row_mt = getattr(args, "aom_row_mt", None)
    if row_mt is None:
        row_mt = 0 if args.mode == "aom-ld" else 1
    command = [encoder, "--cpu-used=0", "--end-usage=q", "--passes=1", f"--threads={args.threads}",
               f"--row-mt={row_mt}",
               "--tile-columns=0", "--tile-rows=0", "--obu", "--bit-depth=10",
               "--input-bit-depth=10", f"--limit={args.frames}"]
    if args.mode in ("aom-ld", "avm"):
        command += ["--good", "--lag-in-frames=0", "--auto-alt-ref=0", "--enable-fwd-kf=0"]
        distance = getattr(args, "aom_ld_kf_distance", None)
        command += ["--disable-kf"] if distance is None else [f"--kf-min-dist={distance}", f"--kf-max-dist={distance}"]
    q_option = "qp" if args.mode == "avm" else "cq-level"
    return command + [f"--{q_option}={args.q}", "-o", stream, source]


def run(command, stage, out, report, timeout, env):
    command = list(map(str, command))
    log_path = out / f"{stage}.log"
    record = {"stage": stage, "command": command, "cwd": str(out), "log": log_path.name}
    report["commands"].append(record)
    began = time.perf_counter()
    with log_path.open("xb") as log:
        try:
            process = subprocess.run(command, cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT,
                                     timeout=timeout, check=False)
            record["exit_code"] = process.returncode
        except subprocess.TimeoutExpired:
            record["timeout_seconds"] = timeout
            raise
        finally:
            record["wall_seconds_diagnostic"] = time.perf_counter() - began
    if record["exit_code"]:
        raise RuntimeError(f"{stage} exit {record['exit_code']}; see {log_path.name}")


def raw_sha_exact(path, expected_bytes):
    actual_size = path.stat().st_size
    if actual_size != expected_bytes:
        raise ValueError(f"{path.name}: expected {expected_bytes} raw bytes, got {actual_size}")
    return file_sha(path)


def recon_sha_exact(internal, decoded, expected_bytes):
    actual_size = internal.stat().st_size
    if actual_size != expected_bytes:
        raise ValueError(f"{internal.name}: expected {expected_bytes} raw bytes, got {actual_size}")
    digest = hashlib.sha256()
    with internal.open("rb") as a, decoded.open("rb") as b:
        offset = 0
        while first := a.read(CHUNK):
            second = b.read(CHUNK)
            if first != second:
                delta = next((i for i, (x, y) in enumerate(zip(first, second)) if x != y), len(second))
                raise ValueError(f"fixed AVM reconstruction differs from encoder reconstruction at byte {offset + delta}")
            digest.update(first)
            offset += len(first)
        if offset != expected_bytes or b.read(1):
            raise ValueError("unexpected reconstruction length during comparison")
    return digest.hexdigest()


def read_metrics(path, frames):
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data["frames"]
    if len(rows) != frames:
        raise ValueError(f"VMAF emitted {len(rows)} frames, expected {frames}")
    values = {name: [] for name in ("v1", "neg")}
    for index, row in enumerate(rows):
        if type(row["frameNum"]) is not int or row["frameNum"] != index:
            raise ValueError(f"unexpected VMAF display frame index at {index}")
        for name in values:
            value = row["metrics"][name]
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"nonfinite or nonnumeric VMAF {name} at frame {index}")
            values[name].append(value)
    summaries = {}
    for name, scores in values.items():
        score = math.fsum(scores) / frames
        pooled = data["pooled_metrics"][name]["mean"]
        if type(pooled) not in (int, float) or not math.isfinite(pooled) or not math.isclose(score, pooled, abs_tol=2e-6):
            raise ValueError(f"VMAF {name} pooled mean disagrees with the complete frame list")
        summaries[name] = {"mean": score, "min": min(scores), "max": max(scores)}
    return summaries


def hash_arg(value):
    if not re.fullmatch(r"[0-9a-fA-F]{64}", value):
        raise argparse.ArgumentTypeError("expected 64 hexadecimal SHA-256 digits")
    return value.lower()


def fps_arg(value):
    try:
        fps = Fraction(value.replace(":", "/"))
        if fps > 0:
            return fps
    except (ValueError, ZeroDivisionError):
        pass
    raise argparse.ArgumentTypeError("expected positive frame rate, e.g. 24000/1001")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("svt", "aom", "aom-ld", "avm", "x264-ld"), required=True)
    for name in ("input", "encoder", "decoder", "vmaf", "v1-model", "neg-model", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("width", "height", "frames", "q"):
        parser.add_argument(f"--{name}", type=int, required=True)
    parser.add_argument("--fps", type=fps_arg, help="optionally demand exact native Y4M rate")
    parser.add_argument("--threads", type=int, help="default 4 for aom, 1 for other modes")
    parser.add_argument("--aom-row-mt", type=int, choices=(0, 1),
                        help="AOM only: row-mt override (aom-ld default 0, aom default 1)")
    parser.add_argument("--aom-ld-kf-distance", type=int,
                        help="aom-ld only: use a fixed interval rather than --disable-kf")
    parser.add_argument("--motion-opt", choices=("off", "rd", "wide", "half", "sharp", "quarter"), help="SVT only; default off")
    parser.add_argument("--entropy-adapt", choices=("off", "on"), help="SVT only; default off")
    parser.add_argument("--cdf-inherit", choices=("off", "on"),
                        help="SVT only; cross-frame CDF inheritance, requires entropy adaptation (default off)")
    parser.add_argument("--inter-skip", choices=("off", "rd"), help="SVT only; default off")
    parser.add_argument("--ref-period", type=int, choices=(1, 2, 4, 8), help="SVT only; default 1")
    parser.add_argument("--key-qp", type=int, help="SVT only; first video KEY, 1..255 (default inherits --q)")
    parser.add_argument("--anchor-qp", type=int, help="SVT dual ref only; long-slot refresh P, 1..255")
    parser.add_argument("--inter-fine", choices=("off", "rd"), help="SVT only; default off")
    parser.add_argument("--inter-near", choices=("off", "rd"),
                        help="SVT only; test the exact DRL0 predictor in RD (default off)")
    parser.add_argument("--inter-tail", choices=("off", "rd"),
                        help="SVT only; experimental inter residual tail pruning (default off)")
    parser.add_argument("--dual-ref-period", type=int, choices=(0, 2, 4, 8), help="SVT only; default 0")
    parser.add_argument("--dual-ref-policy", choices=("auto", "last", "long", "block"), help="SVT only; default auto")
    parser.add_argument("--dual-ref-cadence", choices=("fixed", "adaptive"),
                        help="SVT only; fixed by default, adaptive requires block and explicit period 4")
    parser.add_argument("--preset", type=int, choices=(0, 4, 8, 12),
                        help="SVT only; existing placeholder preset (default 4)")
    parser.add_argument("--timeout", type=int, default=14400, help="timeout per subprocess in seconds")
    for name in ("input", "encoder", "decoder"):
        parser.add_argument(f"--expect-{name}-sha256", type=hash_arg)
    parser.add_argument("--keep-raw", action="store_true", help="retain raw files on success (always kept on failure)")
    args = parser.parse_args(argv)
    args.threads = args.threads if args.threads is not None else (4 if args.mode == "aom" else 1)
    if args.aom_row_mt is not None and not args.mode.startswith("aom"):
        parser.error("--aom-row-mt is specific to AOM")
    if args.aom_ld_kf_distance is not None and (args.mode != "aom-ld" or args.aom_ld_kf_distance < args.frames):
        parser.error("--aom-ld-kf-distance is for aom-ld only and must be at least the full frame count")
    if args.width < 2 or args.height < 2 or args.width % 2 or args.height % 2:
        parser.error("native 4:2:0 width and height must be positive and even")
    if args.frames < 2 or args.timeout < 1 or args.threads < 1:
        parser.error("at least two frames, positive timeout and positive thread count required")
    if args.mode == "svt":
        if args.width % 8 or args.height % 8 or args.width > 4096 or args.height > 2160 or args.threads != 1:
            parser.error("SVT requires geometry divisible by eight within 4096x2160 and exactly one thread")
        args.motion_opt = args.motion_opt or "off"
        args.preset = args.preset if args.preset is not None else 4
        if args.key_qp is not None and not 1 <= args.key_qp <= 255:
            parser.error("--key-qp must be in 1..255")
        if args.anchor_qp is not None and (not 1 <= args.anchor_qp <= 255 or not args.dual_ref_period):
            parser.error("--anchor-qp requires 1..255 and --dual-ref-period")
        if args.inter_fine == "rd" and (args.motion_opt != "quarter" or args.inter_skip == "rd"):
            parser.error("--inter-fine rd requires quarter motion and skip RD off")
        if args.dual_ref_period and (args.motion_opt != "quarter" or (args.ref_period or 1) != 1):
            parser.error("--dual-ref-period requires --motion-opt quarter and --ref-period 1")
        if args.dual_ref_policy not in (None, "auto") and not args.dual_ref_period:
            parser.error("explicit --dual-ref-policy requires --dual-ref-period")
        if args.dual_ref_policy == "block" and args.inter_skip == "rd":
            parser.error("block dual reference requires inter-skip off")
        if args.dual_ref_cadence == "adaptive" and (args.dual_ref_policy != "block" or args.dual_ref_period != 4):
            parser.error("adaptive cadence requires --dual-ref-policy block and --dual-ref-period 4")
        if args.inter_near == "rd" and (args.motion_opt != "quarter" or args.inter_skip == "rd"):
            parser.error("--inter-near rd requires quarter motion and skip RD off")
        if args.inter_tail == "rd" and (args.motion_opt != "quarter" or args.inter_skip == "rd" or
                                        (args.dual_ref_period and args.dual_ref_policy != "block")):
            parser.error("--inter-tail rd requires quarter motion, skip RD off, and block policy if dual references are enabled")
        if args.cdf_inherit == "on" and args.entropy_adapt != "on":
            parser.error("--cdf-inherit on requires --entropy-adapt on")
    elif any(value is not None for value in (args.motion_opt, args.preset, args.entropy_adapt,
                                            args.inter_skip, args.ref_period, args.key_qp, args.inter_fine,
                                            args.dual_ref_period, args.dual_ref_policy, args.anchor_qp,
                                            args.dual_ref_cadence, args.inter_tail, args.inter_near,
                                            args.cdf_inherit)):
        parser.error("SVT-only quality/partition/motion flags specified for another encoder")
    if args.mode == "x264-ld" and (args.frames > 240 or args.threads != 1):
        parser.error("the x264 diagnostic requires <=240 frames and exactly one thread")
    lo, hi = {"svt": (1, 255), "aom": (0, 63), "aom-ld": (0, 63),
              "avm": (-48, 255), "x264-ld": (0, 51)}[args.mode]
    if not lo <= args.q <= hi:
        parser.error(f"--q for {args.mode} must be in {lo}..{hi}")
    return args


def main(argv=None):
    args = parse_args(argv)
    out = args.out.resolve()
    try:
        out.mkdir(parents=True, exist_ok=False)
    except OSError as exc:
        print(f"Cannot create a fresh output directory: {exc}", file=sys.stderr)
        return 2
    result_path = out / "result.json"
    report = {"schema": 1, "status": "RUNNING", "mode": args.mode, "q": args.q,
              "codec": "av1" if args.mode.startswith("aom") else "h264" if args.mode == "x264-ld" else "av2",
              "frames": args.frames, "width": args.width, "height": args.height, "threads": args.threads,
              "motion_opt": args.motion_opt, "preset": args.preset,
              "entropy_adapt": (args.entropy_adapt or "off") if args.mode == "svt" else None,
              "inter_skip": (args.inter_skip or "off") if args.mode == "svt" else None,
              "ref_period": (args.ref_period or 1) if args.mode == "svt" else None,
              "key_qp": args.key_qp,
              "anchor_qp": args.anchor_qp,
              "inter_fine": (args.inter_fine or "off") if args.mode == "svt" else None,
              "dual_ref_period": (args.dual_ref_period or 0) if args.mode == "svt" else None,
              "dual_ref_policy": (args.dual_ref_policy or "auto") if args.mode == "svt" else None,
              "commands": [], "tools": {}, "models": {},
              "size_scope": "complete native elementary stream file, including codec-specific OBU framing",
              "performance_scope": "diagnostic only; includes input/bitstream I/O and, for SVT, recon export"}
    # Optional deviations from historical defaults only.
    if args.dual_ref_cadence == "adaptive":
        report["dual_ref_cadence"] = "adaptive"
    if args.inter_near == "rd":
        report["inter_near"] = "rd"
    if args.inter_tail == "rd":
        report["inter_tail"] = "rd"
    if args.cdf_inherit == "on":
        report["cdf_inherit"] = "on"

    def save():
        temporary = result_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(result_path)

    reference, stream, internal, decoded = (out / name for name in
                                            ("reference.yuv", "stream.obu", "internal.yuv", "decoded.yuv"))
    save()
    try:
        source = args.input.resolve(strict=True)
        report["runner"] = identity(Path(__file__))
        report["tools"]["encoder"] = identity(args.encoder, args.expect_encoder_sha256 or
                                              (AVMENC_SHA if args.mode == "avm" else None))
        report["tools"]["decoder"] = identity(args.decoder, args.expect_decoder_sha256 or
                                              (AVMDEC_SHA if report["codec"] == "av2" else None))
        report["tools"]["vmaf"] = identity(args.vmaf)
        search_dirs = sorted({Path(tool["path"]).parent for tool in report["tools"].values()})
        report["local_dlls"] = [identity(path) for directory in search_dirs for path in sorted(directory.glob("*.dll"))]
        for name, model in (("v1", args.v1_model), ("neg", args.neg_model)):
            actual = identity(model)
            report["models"][name] = actual
            frozen = out / f"{name}.json"
            shutil.copyfile(actual["path"], frozen)
            identity(frozen, actual["sha256"])
        if report["models"]["v1"]["sha256"] == report["models"]["neg"]["sha256"]:
            raise ValueError("V1 and NEG models must be distinct")
        report["source"] = unpack_y4m(source, reference, args.width, args.height, args.frames,
                                      expected_fps=args.fps, expected_sha=args.expect_input_sha256)
        report["input_sha256"] = report["source"]["sha256"]
        expected_raw_bytes = report["source"]["frame_bytes"] * args.frames
        report["decoded_bytes_expected"] = expected_raw_bytes
        env = {k: v for k, v in os.environ.items() if not k.upper().startswith("SVT_AV2_TEST_")}
        tool = {key: value["path"] for key, value in report["tools"].items()}
        save()
        run(encode_command(args, tool["encoder"], source, stream, internal), "encode", out, report, args.timeout, env)
        report.update(bytes=stream.stat().st_size, stream_sha256=file_sha(stream))
        if not report["bytes"]:
            raise ValueError("encoded elementary stream is empty")
        if file_sha(source) != report["input_sha256"]:
            raise ValueError("source changed between frame extraction and encoding")
        if args.mode == "svt":
            report["internal_sha256_before_decode"] = raw_sha_exact(internal, expected_raw_bytes)
        if args.mode == "x264-ld":
            decode = [tool["decoder"], "-hide_banner", "-nostdin", "-loglevel", "error", "-n",
                      "-threads", 1, "-c:v", "h264", "-i", stream, "-an",
                      "-pix_fmt", "yuv420p10le", "-f", "rawvideo", decoded]
        else:
            decode = [tool["decoder"], f"--codec={report['codec']}", "--rawvideo", "--output-bit-depth=10",
                      "--summary", "--threads=1", "-o", decoded, stream]
        run(decode, "decode", out, report, args.timeout, env)
        report["decoded_sha256"] = raw_sha_exact(decoded, expected_raw_bytes)
        report["decoded_bytes"] = decoded.stat().st_size
        if args.mode == "svt":
            report["internal_sha256"] = recon_sha_exact(internal, decoded, expected_raw_bytes)
            if report["internal_sha256"] != report["internal_sha256_before_decode"] or report["internal_sha256"] != report["decoded_sha256"]:
                raise ValueError("encoder reconstruction or decoded picture changed during verification")
            report["decoder_exact"] = True
        run([tool["vmaf"], "--reference", reference.name, "--distorted", decoded.name,
             "--width", args.width, "--height", args.height, "--pixel_format", "420", "--bitdepth", "10",
             "--model", "path=v1.json:name=v1", "--model", "path=neg.json:name=neg", "--threads", 1,
             "--json", "--output", "metrics.json"], "score", out, report, args.timeout, env)
        summaries = read_metrics(out / "metrics.json", args.frames)
        report.update(v1=summaries["v1"]["mean"], neg=summaries["neg"]["mean"], quality=summaries,
                      metrics_sha256=file_sha(out / "metrics.json"), status="PASS_FIXED_DECODE_SCORED")
    except KeyboardInterrupt:
        report.update(status="FAIL", error="interrupted")
        save()
        return 130
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
        report.update(status="FAIL", error=str(exc))
    if report["status"] == "PASS_FIXED_DECODE_SCORED" and not args.keep_raw:
        report["raw_cleanup_warnings"] = []
        for raw in (reference, decoded, internal):
            try:
                raw.unlink(missing_ok=True)
            except OSError as exc:
                report["raw_cleanup_warnings"].append(str(exc))
    report["retained_raw_files"] = [raw.name for raw in (reference, decoded, internal) if raw.exists()]
    save()
    print(json.dumps({key: report[key] for key in ("status", "mode", "q", "bytes", "v1", "neg", "error")
                      if key in report}, ensure_ascii=False), flush=True)
    return 0 if report["status"] == "PASS_FIXED_DECODE_SCORED" else 1


if __name__ == "__main__":
    sys.exit(main())
