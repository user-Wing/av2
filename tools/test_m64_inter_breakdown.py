"""Small independent OBU/trace fixtures; no codec executable required."""
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
import unittest

import m64_inter_breakdown as m


def obu(kind, payload=b""):
    left = len(payload) + 1
    size = bytearray()
    while left >= 128:
        size.append(0x80 | (left & 0x7f))
        left >>= 7
    size.append(left)
    return bytes(size) + bytes([kind << 2]) + payload


SEQ_SINGLE = bytes.fromhex("804600d577f86e000000ee0000000c00db8002")
SEQ_DUAL = bytes.fromhex("804600d577f86e000000ee2000000c00db8002")


def tile(index, pad=0, refresh=1, slot=None, primary=31, entropy_adaptation=1):
    prefix = "111" + ("1" if index else "") + "10" + f"{index & 255:08b}"
    if index:
        # Explicit primary/reference inheritance, refresh, logical map, tools.
        mapped = slot if isinstance(slot, tuple) else () if slot is None else (slot,)
        prefix += (f"{primary:05b}" + (f"{refresh:02b}" if slot is not None else str(refresh)) +
                   f"1{max(1, len(mapped)):03b}" + ''.join(str(i) for i in mapped) +
                   "10000011" + str(1 - entropy_adaptation))
    leading = int(prefix.ljust(40, "0"), 2).to_bytes(5, "big")
    return leading + b"\xaa" * (18 + pad)


def stream(frames, period=1):
    return (obu(2) + obu(1, SEQ_SINGLE) + obu(4, tile(0)) +
            b"".join(obu(2) + obu(7, tile(i, refresh=int(i % period == 0))) for i in range(1, frames)))


def trace(index):
    return {"schema": 1, "order_hint": index & 255, "width": 128, "height": 64, "bit_depth": 10,
            "chroma_format": 1, "base_q_idx": 138, "mv_half": 1, "entropy_adaptation": 1,
            "tile_header_bytes": 5, "tile_entropy_bytes": 18, "tile_payload_bytes": 23,
            "leaf_counts": {"intra": 1, "inter": 2, "skip_txfm": 1, "newmv": 1,
                            "zero_mv": 1, "fractional_mv": 1},
            "coeff_slots_yuv": [3072, 1024, 1024], "nonzero_yuv": [2, 1, 0],
            "inter_nonzero_yuv": [1, 0, 0], "range_proxy_q12": {
                "partition": 8192, "motion": 36864, "intra_mode": 24576,
                "coeff_yuv": [400000, 80000, 18000], "total": 567632}}


class BreakdownTests(unittest.TestCase):
    def test_actual_key_qindex_and_quarter_p_qindex(self):
        def pack(bits):
            return int(bits.ljust(56, "0"), 2).to_bytes(7, "big") + b"\xaa" * 18

        key = pack("11110" + "00000000" + "000" + "100" + f"{188:09b}")
        p = pack("111110" + "00000001" + "1111111001" + "100" + "1" + "010" + "0" + "100" + f"{139:09b}")
        raw = obu(2) + obu(1, SEQ_SINGLE) + obu(4, key) + obu(2) + obu(7, p)
        frames = m.frame_sizes(raw, (1920, 1080, 10))
        self.assertEqual([f["base_q_idx"] for f in frames], [188, 139])
        self.assertEqual(frames[1]["mv_half"], 2)
        self.assertEqual(frames[1]["interpolation"], "sharp")
        self.assertTrue(frames[1]["refresh_slot0"])
        with self.assertRaisesRegex(ValueError, "geometry"):
            m.frame_sizes(raw, (1919, 1080, 10))
        wrong = trace(1)
        wrong["mv_half"] = 2
        with self.assertRaisesRegex(ValueError, "base_q_idx does not match"):
            m.breakdown(raw, [wrong], (1920, 1080, 10))

    def test_verified_frame_rollup(self):
        raw = stream(3)
        rows = [trace(i) for i in (1, 2)]
        lines = "progress material\n" + "\n".join(m.TRACE_PREFIX + " " + json.dumps(row) for row in rows)
        parsed = m.breakdown(raw, m.load_trace(io.StringIO(lines)))
        self.assertTrue(parsed["trace_verified"])
        self.assertEqual(parsed["key_bytes"], 29 + len(SEQ_SINGLE))
        self.assertEqual(parsed["p_bytes"], 54)
        self.assertEqual(parsed["key_bytes"] + parsed["p_bytes"], len(raw))
        self.assertEqual(parsed["p_totals"]["nonzero_yuv"], [4, 2, 0])
        self.assertEqual(parsed["p_totals"]["tile_entropy_bytes"], 36)
        self.assertEqual(parsed["p_totals"]["range_proxy_q12"]["total"], 2 * 567632)
        self.assertEqual(parsed["frames"][2]["prefix_and_obu_overhead_bytes"], 4)
        self.assertEqual(parsed["frames"][2]["flush_and_rounding_delta_q12"], 18 * 8 * 4096 - 567632)
        self.assertNotIn("coeff_yuv_bytes", parsed["p_totals"])

    def test_large_obu_and_bytes_only(self):
        prefix = stream(1)
        suffix = obu(2) + obu(7, tile(1, pad=16384))
        report = m.breakdown(prefix + suffix)
        self.assertFalse(report["trace_verified"])
        self.assertEqual(report["p_bytes"], len(suffix))
        self.assertEqual(report["frames"][1]["tile_payload_bytes"], 16407)
        self.assertEqual(report["frames"][1]["offset"], len(prefix))

    def test_wrapped_order_and_wrong_record_order(self):
        rows = [trace(i) for i in range(1, 259)]
        report = m.breakdown(stream(259), rows)
        self.assertEqual(report["frames"][256]["order_hint"], 0)
        self.assertEqual(report["frames"][257]["order_hint"], 1)
        rows[253], rows[254] = rows[254], rows[253]
        with self.assertRaisesRegex(ValueError, "order hint"):
            m.breakdown(stream(259), rows)

    def test_retained_reference_reads_real_bit(self):
        rows = [trace(i) for i in range(1, 7)]
        frames = m.breakdown(stream(7, period=4), rows)["frames"]
        self.assertEqual([f["refresh_slot0"] for f in frames[1:]], [0, 0, 0, 1, 0, 0])
        self.assertEqual([f["reference_display_index"] for f in frames[1:]], [0, 0, 0, 0, 4, 4])

    def test_primary_cdf_reference_is_explicit_logical_rank0(self):
        def emit(i, primary=31, slot=0, refresh=1, entropy_adaptation=1):
            return obu(2) + obu(7, tile(i, refresh=refresh, slot=slot, primary=primary,
                                       entropy_adaptation=entropy_adaptation))

        key = obu(2) + obu(1, SEQ_DUAL) + obu(4, tile(0))
        raw = key + emit(1, 16, refresh=3) + emit(2) + emit(3, 16, (0, 1)) + emit(4, 16, 1)
        frames = m.frame_sizes(raw)
        self.assertEqual([f["cdf_inherit"] for f in frames], [False, True, False, True, True])
        self.assertEqual([f["reference_display_indices"] for f in frames[1:]], [[0], [1], [2, 1], [1]])
        for unsupported in (0, 17, 23, 24):
            with self.subTest(primary=unsupported), self.assertRaisesRegex(ValueError, "explicit PRIMARY_REF_NONE"):
                m.frame_sizes(key + emit(1, unsupported))
        with self.assertRaisesRegex(ValueError, "without adaptation"):
            m.frame_sizes(key + emit(1, 16, entropy_adaptation=0))

    def test_two_physical_slots_map_one_logical_reference_before_refresh(self):
        data = obu(2) + obu(1, SEQ_DUAL) + obu(4, tile(0))
        before = data + obu(2) + obu(7, tile(1, slot=1))
        with self.assertRaisesRegex(ValueError, "nonexistent physical reference"):
            m.breakdown(before)
        data += b"".join(obu(2) + obu(7, tile(i, refresh=3 if i % 4 == 0 else 1,
                                             slot=i % 2 if i > 4 else 0))
                         for i in range(1, 259))
        report = m.breakdown(data)
        frames = report["frames"]
        self.assertEqual(report["dpb_slots"], 2)
        self.assertEqual(report["p_reference_slot_counts"], [131, 127])
        self.assertEqual([f["refresh_mask"] for f in frames[:6]], [3, 1, 1, 1, 3, 1])
        self.assertEqual([f["reference_display_index"] for f in frames[1:8]], [0, 1, 2, 3, 4, 5, 4])
        self.assertEqual((frames[255]["reference_display_index"], frames[256]["order_hint"],
                          frames[257]["reference_display_index"]), (252, 0, 256))

    def test_two_logical_refs_require_two_distinct_resident_pictures(self):
        def emit(i, refresh, rank):
            return obu(2) + obu(7, tile(i, refresh=refresh, slot=rank))

        key = obu(2) + obu(1, SEQ_DUAL) + obu(4, tile(0))
        with self.assertRaisesRegex(ValueError, "nonexistent physical reference"):
            m.breakdown(key + emit(1, 3, (0, 1)))
        aliased = key + emit(1, 3, 0)
        with self.assertRaisesRegex(ValueError, "must name distinct pictures"):
            m.breakdown(aliased + emit(2, 1, (0, 1)))
        distinct = aliased + emit(2, 1, 0)
        with self.assertRaisesRegex(ValueError, "canonical two-reference order"):
            m.breakdown(distinct + emit(3, 3, (1, 0)))
        report = m.breakdown(distinct + emit(3, 3, (0, 1)) + emit(4, 1, 1))
        self.assertEqual(report["p_two_logical_reference_frames"], 1)
        self.assertEqual(report["p_reference_slot_counts"], [2, 1])
        self.assertEqual(report["frames"][3]["reference_display_indices"], [2, 1])
        self.assertEqual(report["frames"][4]["reference_display_index"], 3)

    def test_rejects_wrong_trace_count_or_truncated_stream(self):
        for rows in ([], [trace(1), trace(2)]):
            with self.assertRaisesRegex(ValueError, "expected 1 P trace"):
                m.breakdown(stream(2), rows)
        for data in (b"", stream(2)[:-2], stream(1) + obu(2), obu(1, b"x")):
            with self.subTest(data=data), self.assertRaises(ValueError):
                m.breakdown(data)
        with self.assertRaisesRegex(ValueError, "bitstream order hint"):
            m.breakdown(stream(1) + obu(2) + obu(7, tile(2)))

    def test_rejects_inconsistent_stats(self):
        changes = [("tile_header_bytes", 2, "tile lengths"), ("order_hint", 3, "order hint"),
                   ("mv_half", 0, "does not match bitstream"), ("base_q_idx", True, "unsigned integer"),
                   ("nonzero_yuv", [0, 1, 0], "coded coefficients")]
        for key, value, error in changes:
            row = deepcopy(trace(1))
            row[key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, error):
                m.breakdown(stream(2), [row])
        row = trace(1)
        row["range_proxy_q12"]["total"] += 1
        with self.assertRaisesRegex(ValueError, "bucket sum"):
            m.breakdown(stream(2), [row])
        row = trace(1)
        row["range_proxy_q12"]["coeff_yuv"][0] += 50000
        row["range_proxy_q12"]["total"] += 50000
        with self.assertRaisesRegex(ValueError, "finalized entropy size bound"):
            m.breakdown(stream(2), [row])

    def test_rejects_duplicate_json_and_malformed_prefix(self):
        for line in ('SVT_AV2_INTER_TRACE {"schema":1,"schema":1}', 'SVT_AV2_INTER_TRACE',
                     'SVT_AV2_INTER_TRACE []', 'SVT_AV2_INTER_TRACE error'):
            with self.subTest(line=line), self.assertRaisesRegex(ValueError, "trace line 1"):
                list(m.load_trace([line]))

    def test_cli_preserves_existing_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, dest = (Path(tmp) / name for name in ("input.obu", "report.json"))
            source.write_bytes(stream(2))
            args = ["--stream", str(source), "--out", str(dest)]
            self.assertEqual(m.main(args), 0)
            first = dest.read_bytes()
            from contextlib import redirect_stderr
            with redirect_stderr(io.StringIO()):
                self.assertEqual(m.main(args), 1)
            self.assertEqual(dest.read_bytes(), first)


if __name__ == "__main__":
    unittest.main()
