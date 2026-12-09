#!/usr/bin/env python3
"""Join SVT's formal P-tile trace with exact KEY/P elementary-stream sizes.

Capture stderr separately when encoding with SVT_AV2_INTER_TRACE=1, then run:
  python tools/m64_inter_breakdown.py --stream stream.obu --trace trace.log --out breakdown.json
Omit --trace for an actual-byte-only report. This is a reader for the current
single-tile, immediate-output LD-P SVT subset, not a general AV2 decoder.

Q12 buckets are deltas of the live arithmetic coder's range-width tell, not
byte counts or the RD estimator. The motion bucket includes intra/inter and
inter skip flags, inter mode, DRL, and MV syntax together. Intra mode and coded
residual syntax (including TX/zero-block headers) are separate. Only frame,
container-within-stream, tile-header and whole entropy-payload bytes are exact.
"""
import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys

from m4_stream import Bits, obus, sequence

TRACE_PREFIX = "SVT_AV2_INTER_TRACE"
LEAF_FIELDS = ("intra", "inter", "skip_txfm", "newmv", "zero_mv", "fractional_mv")
PROXY_FIELDS = ("partition", "motion", "intra_mode")
PLANE_FIELDS = ("coeff_slots_yuv", "nonzero_yuv", "inter_nonzero_yuv")
PROFILE_FIELDS = ("width", "height", "bit_depth", "chroma_format")


@dataclass(frozen=True)
class Obu:
    kind: int
    payload: bytes
    offset: int


def frame_prefix(payload, inter, geometry=None, slots=1, expected_qm12=None, gdf_key=False):
    """Read explicit reference mapping, optionally the actual qindex for 64x64 SB profiles."""
    b = Bits(payload)
    b.expect(1, 1, "is_first_tile_group")
    if b.uvlc() != 0 or b.uvlc() != 0:
        raise ValueError("nonzero multi-frame or sequence header ID")
    if inter:
        b.expect(1, 1, "INTER_FRAME discriminator")
    b.expect(1, 1, "immediate output")
    b.expect(1, 0, "frame size override")
    prefix = {"order_hint": b.read(8), "cdf_inherit": False}
    if inter:
        primary = b.read(5)
        if primary not in (31, 16):
            raise ValueError("expected explicit PRIMARY_REF_NONE or CDF inheritance from logical rank 0")
        prefix["cdf_inherit"] = primary == 16
        prefix["refresh_mask"] = b.read(slots)
        prefix["refresh_slot0"] = prefix["refresh_mask"] & 1
        b.expect(1, 1, "explicit logical reference map")
        count = b.read(3)
        if not 1 <= count <= slots:
            raise ValueError("unsupported explicit logical reference count")
        indices = [b.read(slots - 1) for _ in range(count)]
        if count == 2 and indices != [0, 1]:
            raise ValueError("expected the canonical two-reference order [0,1]")
        prefix["logical_reference_count"] = count
        prefix["reference_slots"] = indices
        if count == 1:
            prefix["reference_slot"] = indices[0]
        b.expect(1, 1, "screen content enabled")
        prefix["mv_half"] = 1 - b.read(1)
        b.expect(1, 0, "intrabc disabled")
        if prefix["mv_half"]:
            if b.read(1):
                prefix["mv_half"] = 2
            else:
                b.expect(1, 0, "fixed half-luma-pel precision")
        b.expect(1, 0, "fixed interpolation filter")
        interp = b.read(2)
        if interp != 3 and not (interp == 2 and prefix["mv_half"]):
            raise ValueError("unexpected interpolation filter for this SVT profile")
        prefix["interpolation"] = "sharp" if interp == 2 else "bilinear"
        prefix["entropy_adaptation"] = 1 - b.read(1)
        if prefix["cdf_inherit"] and not prefix["entropy_adaptation"]:
            raise ValueError("CDF inheritance without adaptation is outside this SVT profile")
    if geometry is not None:
        width, height, bit_depth = geometry
        if not (8 <= width <= 4096 and 8 <= height <= 2160 and
                width % 8 == height % 8 == 0 and bit_depth in (8, 10)):
            raise ValueError("invalid geometry for the single-tile 64x64 profile")
        if not inter:
            b.expect(2, 0, "KEY screen tools and intra block copy disabled")
            prefix["entropy_adaptation"] = 1 - b.read(1)
        # For these limits, one tile meets all maximum width/area constraints.
        b.expect(1, 1, "uniform tile spacing")
        if width > 64:
            b.expect(1, 0, "single tile column")
        if height > 64:
            b.expect(1, 0, "single tile row")
        prefix["base_q_idx"] = b.read(8 if bit_depth == 8 else 9)
        if not 1 <= prefix["base_q_idx"] <= (255 if bit_depth == 8 else 303):
            raise ValueError("invalid base qindex for this SVT profile")
        if expected_qm12 is not None or gdf_key:
            b.expect(1, 0, "segmentation")
            b.expect(1, int(bool(expected_qm12)), "using_qmatrix")
            if expected_qm12:
                b.expect(4, 12, "QM12 luma level")
                b.expect(1, 1, "QM12 shared chroma level")
        if gdf_key:
            b.expect(3, 0, "delta Q and deblocking")
            b.expect(1, int(not inter), "GDF on KEY only")
            if not inter:
                if width > 64 or height > 64:
                    b.expect(1, 0, "frame-wide GDF")
                prefix["gdf_model_scale"] = b.read(4)
                if prefix["gdf_model_scale"] != (13 if height >= 2160 else 11):
                    raise ValueError("unexpected GDF model/scale")
    return prefix


def frame_sizes(data, geometry=None, *, expected_cfl=None, expected_ist=None, expected_ibp=False, qm12_scope=None, gdf_key=False):
    """Require an exact OBU grouping so a truncated/partial run is not hidden."""
    frames = []
    pending = []
    reference_indices = []

    def finish(end):
        index = len(frames)
        kinds = (2, 1, 4) if index == 0 else (2, 7)
        if tuple(obu.kind for obu in pending) != kinds:
            raise ValueError(f"frame {index}: expected OBU layout {kinds}")
        if any(not obu.payload for obu in pending[1:]):
            raise ValueError(f"frame {index}: empty sequence or frame payload")
        if index == 0:
            seq = sequence(pending[1].payload, allow_cfl=expected_cfl is not None,
                           allow_ist=expected_ist is not None, expected_ibp=expected_ibp, expected_gdf=gdf_key)
            if expected_cfl is not None and seq['cfl'] != expected_cfl:
                raise ValueError('sequence CfL does not match the selected control')
            if expected_ist is not None and seq['intra_ist'] != expected_ist:
                raise ValueError('sequence intra IST does not match the selected control')
            if seq["slots"] not in (1, 2) or seq["hint_bits"] != 8 or not seq["explicit_map"]:
                raise ValueError("unsupported explicit reference sequence")
            if geometry is not None and tuple(geometry) != (seq["width"], seq["height"], seq["bit_depth"]):
                raise ValueError("requested geometry differs from sequence")
            # CLK signals an all-slots mask, but the spec's duplicate-buffer
            # removal leaves only the lowest slot resident for this profile.
            reference_indices.extend([0] + [None] * (seq["slots"] - 1))
        tile = pending[-1]
        expected_qm12 = None if qm12_scope is None else qm12_scope in ('all', 'p' if index else 'key')
        prefix = frame_prefix(tile.payload, index != 0, geometry, len(reference_indices), expected_qm12, gdf_key)
        if prefix["order_hint"] != (index & 255):
            raise ValueError(f"frame {index}: bitstream order hint {prefix['order_hint']} does not match")
        start = pending[0].offset
        actual = {"display_index": index, "kind": "P" if index else "KEY", **prefix,
                  "offset": start, "bytes": end - start, "tile_payload_bytes": len(tile.payload)}
        actual["dpb_slots"] = len(reference_indices)
        if index:
            mapped = [reference_indices[slot] for slot in prefix["reference_slots"]]
            if any(ref is None for ref in mapped):
                raise ValueError(f"nonexistent physical reference at display index {index}")
            if len(set(mapped)) != len(mapped):
                raise ValueError(f"two logical refs of this profile must name distinct pictures at {index}")
            actual["reference_display_indices"] = mapped
            if len(mapped) == 1:
                actual["reference_display_index"] = mapped[0]
            for slot in range(len(reference_indices)):
                if prefix["refresh_mask"] & (1 << slot):
                    reference_indices[slot] = index
        else:
            actual["refresh_mask"] = (1 << len(reference_indices)) - 1
        # Only these bytes belong to the containing TD and OBU wrappers (and
        # the sequence OBU on KEY); the arithmetic buckets are a separate unit.
        actual["prefix_and_obu_overhead_bytes"] = actual["bytes"] - actual["tile_payload_bytes"]
        frames.append(actual)

    for kind, payload, offset in obus(data):
        if kind == 2:
            if payload:
                raise ValueError("nonempty temporal delimiter")
            if pending:
                finish(offset)
                pending.clear()
        elif not pending:
            raise ValueError("stream must begin with a temporal delimiter")
        pending.append(Obu(kind, payload, offset))
    if not pending:
        raise ValueError("empty stream")
    finish(len(data))
    return frames


def object_unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON field {key}")
        result[key] = value
    return result


def load_trace(lines):
    for lineno, line in enumerate(lines, 1):
        if not line.startswith(TRACE_PREFIX):
            continue
        prefix, sep, payload = line.partition(" ")
        if prefix != TRACE_PREFIX or not sep:
            raise ValueError(f"trace line {lineno}: malformed prefix")
        try:
            row = json.loads(payload, object_pairs_hook=object_unique)
            if not isinstance(row, dict):
                raise ValueError("expected a JSON object")
        except ValueError as exc:
            raise ValueError(f"trace line {lineno}: {exc}") from exc
        yield row


def uint(value, label):
    if type(value) is not int or not 0 <= value < (1 << 64):
        raise ValueError(f"{label}: expected a nonnegative unsigned integer")
    return value


def plane_counts(value, label):
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{label}: expected Y/U/V values")
    return [uint(n, label) for n in value]


def verify_trace_row(frame, t):
    for k in ("schema", "order_hint", *PROFILE_FIELDS, "base_q_idx", "mv_half", "entropy_adaptation",
              "tile_header_bytes", "tile_entropy_bytes", "tile_payload_bytes"):
        uint(t[k], k)
    if t["schema"] != 1 or t["order_hint"] != frame["order_hint"]:
        raise ValueError("trace schema or order hint does not match bitstream")
    for k in ("mv_half", "entropy_adaptation", "base_q_idx"):
        if k in frame and t[k] != frame[k]:
            raise ValueError(f"{k} does not match bitstream")
    if (not t["width"] or not t["height"] or t["bit_depth"] not in (8, 10) or
            t["chroma_format"] not in (1, 3) or (t["bit_depth"], t["chroma_format"]) == (8, 3) or
            t["mv_half"] not in (0, 1, 2) or t["entropy_adaptation"] not in (0, 1) or
            not 1 <= t["base_q_idx"] <= (255 if t["bit_depth"] == 8 else 303)):
        raise ValueError("invalid P tile profile")
    if (not t["tile_header_bytes"] or not t["tile_entropy_bytes"] or
            t["tile_header_bytes"] + t["tile_entropy_bytes"] != t["tile_payload_bytes"] or
            t["tile_payload_bytes"] != frame["tile_payload_bytes"]):
        raise ValueError("actual tile lengths do not match the stream")
    leaves = t["leaf_counts"]
    for k in LEAF_FIELDS:
        uint(leaves[k], k)
    if (not leaves["intra"] + leaves["inter"] or
            any(leaves[k] > leaves["inter"] for k in LEAF_FIELDS[2:]) or
            leaves["zero_mv"] + leaves["fractional_mv"] > leaves["inter"] or
            (t["mv_half"] == 0 and leaves["fractional_mv"] != 0)):
        raise ValueError("invalid inter/skip/MV leaf counts")
    slots, nonzero, inter_nz = (plane_counts(t[k], k) for k in PLANE_FIELDS)
    if (any(not cap or nz > cap or innz > nz for cap, nz, innz in zip(slots, nonzero, inter_nz)) or
            (leaves["intra"] == 0 and inter_nz != nonzero) or
            (leaves["skip_txfm"] == leaves["inter"] and any(inter_nz)) or
            sum(inter_nz) < leaves["inter"] - leaves["skip_txfm"]):
        raise ValueError("inconsistent coded coefficients or skip count")
    proxy = t["range_proxy_q12"]
    used = sum(uint(proxy[k], k) for k in PROXY_FIELDS) + sum(plane_counts(proxy["coeff_yuv"], "coeff_yuv"))
    if used != uint(proxy["total"], "total"):
        raise ValueError("Q12 bucket sum does not match the pre-flush tell")
    delta = t["tile_entropy_bytes"] * 8 * 4096 - used
    if not 0 <= delta <= 9 * 4096:
        raise ValueError("pre-flush tell does not match the finalized entropy size bound")
    return delta


def breakdown(data, trace=None, geometry=None):
    frames = frame_sizes(data, geometry)
    p_frames = frames[1:]
    slots = frames[0]["dpb_slots"]
    report = {"schema": 1, "stream_sha256": hashlib.sha256(data).hexdigest(), "stream_bytes": len(data),
              "dpb_slots": slots,
              "p_reference_slot_counts": [sum(frame.get("reference_slot") == slot for frame in p_frames)
                                          for slot in range(slots)],
              "p_two_logical_reference_frames": sum(frame["logical_reference_count"] == 2 for frame in p_frames),
              "frames": frames, "key_frames": 1, "p_frames": len(p_frames), "key_bytes": frames[0]["bytes"],
              "p_bytes": sum(frame["bytes"] for frame in p_frames),
              "p_tile_payload_bytes": sum(frame["tile_payload_bytes"] for frame in p_frames),
              "trace_verified": False}
    if trace is None:
        return report
    rows = list(trace)
    if not p_frames or len(rows) != len(p_frames):
        raise ValueError(f"expected {len(p_frames)} P trace records in a nonempty P stream, got {len(rows)}")
    totals = {"leaf_counts": dict.fromkeys(LEAF_FIELDS, 0),
              "range_proxy_q12": {**dict.fromkeys(PROXY_FIELDS, 0), "total": 0, "coeff_yuv": [0, 0, 0]},
              "tile_header_bytes": 0, "tile_entropy_bytes": 0, "flush_and_rounding_delta_q12": 0,
              **{k: [0, 0, 0] for k in PLANE_FIELDS}}
    profile = None
    for frame, row in zip(p_frames, rows):
        try:
            delta = verify_trace_row(frame, row)
            current = {k: row[k] for k in PROFILE_FIELDS}
            if profile is not None and current != profile:
                raise ValueError("unexpected geometry/format change")
            profile = current
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"P frame {frame['display_index']}: {exc}") from exc
        frame["trace"] = row
        frame["flush_and_rounding_delta_q12"] = delta
        totals["flush_and_rounding_delta_q12"] += delta
        for k in ("tile_header_bytes", "tile_entropy_bytes"):
            totals[k] += row[k]
        for k in LEAF_FIELDS:
            totals["leaf_counts"][k] += row["leaf_counts"][k]
        for k in (*PROXY_FIELDS, "total"):
            totals["range_proxy_q12"][k] += row["range_proxy_q12"][k]
        for k in PLANE_FIELDS:
            totals[k] = [a + b for a, b in zip(totals[k], row[k])]
        totals["range_proxy_q12"]["coeff_yuv"] = [a + b for a, b in zip(totals["range_proxy_q12"]["coeff_yuv"],
                                                                          row["range_proxy_q12"]["coeff_yuv"])]
    report.update(trace_verified=True, trace_profile=profile, p_totals=totals,
                  proxy_unit="range coder width-consumption proxy, Q12 bits; never actual bucket bytes",
                  motion_scope="intra/inter, inter skip_txfm, inter mode, DRL and MV syntax",
                  coefficient_scope="coded quantized slots and nonzeros; Q12 includes transform/zero-block syntax")
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stream", type=Path, required=True, help="SVT LD-P AV2 elementary stream")
    p.add_argument("--trace", type=Path, help="stderr captured separately with SVT_AV2_INTER_TRACE=1")
    p.add_argument("--out", type=Path, help="new JSON report (otherwise stdout)")
    p.add_argument("--geometry", type=int, nargs=3, metavar=("WIDTH", "HEIGHT", "BIT_DEPTH"),
                   help="also verify actual KEY/P qindex for the given 64x64 SB profile")
    args = p.parse_args(argv)
    try:
        data = args.stream.read_bytes()
        if args.trace is None:
            report = breakdown(data, geometry=args.geometry)
        else:
            with args.trace.open(encoding="utf-8", errors="replace") as log:
                report = breakdown(data, load_trace(log), args.geometry)
        rendered = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.out is None:
            sys.stdout.write(rendered)
        else:
            with args.out.open("x", encoding="utf-8") as f:
                f.write(rendered)
    except (OSError, ValueError) as exc:
        print(f"m64_inter_breakdown: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
