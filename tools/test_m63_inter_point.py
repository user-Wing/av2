#!/usr/bin/env python3
"""Lightweight m63 runner tests; all encoder/decoder/VMAF invocations are mocked."""
from contextlib import redirect_stderr, redirect_stdout
from fractions import Fraction
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import m63_inter_point as point


class PointTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.y4m = self.root / "input.y4m"
        self.header = b"YUV4MPEG2 W8 H8 F24000:1001 Ip C420p10 XCOLORRANGE=LIMITED\n"
        self.frame0 = bytes(range(192))
        self.frame1 = self.frame0[::-1]
        self.y4m.write_bytes(self.header + b"FRAME\n" + self.frame0 + b"FRAME Xtag=test\n" + self.frame1)
        self.decoder = self.root / "decoder"
        for name in ("encoder", "decoder", "scorer", "v1-model", "neg-model"):
            (self.root / name).write_text(name, encoding="ascii")
        self.calls = []
        self.mismatch = False
        self.bad_metric = False

    def argv(self, mode, out="out", q=30, tail=()):
        args = ["--mode", mode, "--out", str(self.root / out), "--input", str(self.y4m),
                "--width", "8", "--height", "8", "--frames", "2", "--q", str(q),
                "--encoder", str(self.root / "encoder"), "--decoder", str(self.decoder),
                "--vmaf", str(self.root / "scorer"), "--v1-model", str(self.root / "v1-model"),
                "--neg-model", str(self.root / "neg-model"), "--fps", "24000:1001"]
        if mode in ("svt", "avm"):
            args += ["--expect-decoder-sha256", point.file_sha(self.decoder)]
        if mode == "avm":
            args += ["--expect-encoder-sha256", point.file_sha(self.root / "encoder")]
        return args + list(tail)

    def mock_process(self, command, cwd, **kwargs):
        self.calls.append(command)
        executable = Path(command[0]).name
        raw = self.frame0 + self.frame1
        if executable == "encoder":
            (cwd / "stream.obu").write_bytes(b"fake encoded stream")
            if "--export-recon" in command:
                (cwd / "internal.yuv").write_bytes(raw)
        elif executable == "decoder":
            (cwd / "decoded.yuv").write_bytes(raw if not self.mismatch else bytes(len(raw)))
        else:
            result = {"frames": [{"frameNum": 0, "metrics": {"v1": 94.5, "neg": 91.0}},
                                 {"frameNum": 2 if self.bad_metric else 1,
                                  "metrics": {"v1": 95.5, "neg": 93.0}}],
                      "pooled_metrics": {"v1": {"mean": 95.0}, "neg": {"mean": 92.0}}}
            (cwd / "metrics.json").write_text(json.dumps(result), encoding="ascii")
        return subprocess.CompletedProcess(command, 0)

    def run_point(self, *args, **kwargs):
        with patch.object(point.subprocess, "run", side_effect=self.mock_process), \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return point.main(self.argv(*args, **kwargs))

    def read_result(self, out="out"):
        return json.loads((self.root / out / "result.json").read_text(encoding="utf-8"))

    def test_aom_row_mt_defaults_are_separate_and_overridable(self):
        for i, (mode, extra, expected) in enumerate((('aom-ld', (), 0), ('aom', (), 1),
                                                       ('aom-ld', ('--aom-row-mt','1'), 1))):
            out = f'row-case-{i}'
            self.assertEqual(self.run_point(mode, out=out, tail=extra), 0)
            cmd = next(c['command'] for c in self.read_result(out)['commands'] if c['stage']=='encode')
            self.assertEqual([a for a in cmd if a.startswith('--row-mt=')], [f'--row-mt={expected}'])

    def test_extract_frozen_progressive_input(self):
        raw = self.root / "raw.yuv"
        result = point.unpack_y4m(self.y4m, raw, 8, 8, 2, Fraction(24000, 1001), point.file_sha(self.y4m))
        self.assertEqual(raw.read_bytes(), self.frame0 + self.frame1)
        self.assertEqual(result["sha256"], point.file_sha(self.y4m))
        self.assertEqual(result["reference_sha256"], point.file_sha(raw))

    def test_source_count_and_geometry_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "more than"):
            point.unpack_y4m(self.y4m, self.root / "too-few.yuv", 8, 8, 1)
        with self.assertRaisesRegex(ValueError, "geometry"):
            point.unpack_y4m(self.y4m, self.root / "wrong-size.yuv", 8, 16, 2)
        self.y4m.write_bytes(self.y4m.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError, "truncated"):
            point.unpack_y4m(self.y4m, self.root / "trunc.yuv", 8, 8, 2)

    def test_svt_exact_and_no_overwrite(self):
        self.assertEqual(self.run_point("svt", tail=("--motion-opt", "half", "--preset", "0")), 0)
        report = self.read_result()
        self.assertEqual(report["status"], "PASS_FIXED_DECODE_SCORED")
        self.assertTrue(report["decoder_exact"])
        self.assertEqual(report["internal_sha256"], report["decoded_sha256"])
        self.assertEqual(report["quality"]["v1"], {"min": 94.5, "max": 95.5, "mean": 95.0})
        self.assertEqual(report["retained_raw_files"], [])
        self.assertEqual(self.calls[0][-4:], ["--motion-opt", "half", "--preset", "0"])
        self.assertIn("--rawvideo", self.calls[1])
        self.assertIn("--output-bit-depth=10", self.calls[1])
        self.assertEqual(self.run_point("svt"), 2)
        self.assertEqual(self.read_result(), report)

    def test_reconstruction_mismatch_retained_and_blocks_score(self):
        self.mismatch = True
        self.assertEqual(self.run_point("svt"), 1)
        report = self.read_result()
        self.assertEqual(report["status"], "FAIL")
        self.assertIn("differs from encoder reconstruction", report["error"])
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(report["retained_raw_files"], ["reference.yuv", "decoded.yuv", "internal.yuv"])

    def test_aom_tracks_and_avm_quantizer_are_distinct(self):
        for mode in ("aom", "aom-ld", "avm"):
            with self.subTest(mode=mode):
                self.calls.clear()
                self.assertEqual(self.run_point(mode, out=mode, tail=("--keep-raw",)), 0)
                report = self.read_result(mode)
                command = self.calls[0]
                self.assertIn("--cpu-used=0", command)
                self.assertIn("--qp=30" if mode == "avm" else "--cq-level=30", command)
                self.assertIn("--threads=4" if mode == "aom" else "--threads=1", command)
                self.assertEqual("--lag-in-frames=0" in command, mode != "aom")
                self.assertNotIn("--allintra", command)
                self.assertNotIn("--limit=1", command)
                self.assertNotIn("--export-recon", command)
                self.assertNotIn("decoder_exact", report)
                self.assertIn("--codec=av2" if mode == "avm" else "--codec=av1", self.calls[1])
                self.assertEqual(report["retained_raw_files"], ["reference.yuv", "decoded.yuv"])

    def test_fractional_profile_and_x264_diagnostic(self):
        flags = ("--motion-opt", "quarter", "--inter-skip", "rd", "--ref-period", "4", "--entropy-adapt", "on")
        self.assertEqual(self.run_point("svt", tail=flags), 0)
        report = self.read_result()
        self.assertEqual((report["motion_opt"], report["inter_skip"], report["ref_period"]), ("quarter", "rd", 4))
        self.assertEqual(self.calls[0][-6:], ["--entropy-adapt", "on", "--inter-skip", "rd", "--ref-period", "4"])
        self.calls.clear()
        self.assertEqual(self.run_point("x264-ld", out="h264", q=23), 0)
        h264 = self.read_result("h264")
        self.assertEqual(h264["codec"], "h264")
        self.assertNotIn("decoder_exact", h264)
        encode, decode = self.calls[:2]
        self.assertIn("libx264", encode)
        self.assertIn("yuv420p10le", encode)
        self.assertEqual(encode[encode.index("-crf") + 1], "23")
        self.assertIn("bframes=0:rc-lookahead=0:sync-lookahead=0:keyint=240:min-keyint=240:scenecut=0", encode)
        self.assertIn("yuv420p10le", decode)
        self.assertIn("h264", decode)

    def test_video_experiment_flags_recorded(self):
        self.assertEqual(self.run_point("svt", tail=("--motion-opt", "quarter", "--key-qp", "145",
                                                     "--inter-fine", "rd")), 0)
        report = self.read_result()
        self.assertEqual((report["key_qp"], report["inter_fine"]), (145, "rd"))
        self.assertEqual(self.calls[0][-4:], ["--key-qp", "145", "--inter-fine", "rd"])
        bad = (("svt", ("--key-qp", "0")), ("svt", ("--inter-fine", "rd")),
               ("svt", ("--motion-opt", "quarter", "--inter-fine", "rd", "--inter-skip", "rd")),
               ("aom", ("--key-qp", "120")))
        for mode, flags in bad:
            with self.subTest(mode=mode, flags=flags), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                point.parse_args(self.argv(mode, tail=flags))

    def test_dual_ref_point_keeps_exact_replay_arguments(self):
        self.assertEqual(self.run_point("svt", tail=("--motion-opt", "quarter", "--dual-ref-period", "4",
                                                     "--dual-ref-policy", "long", "--anchor-qp", "92")), 0)
        report = self.read_result()
        self.assertEqual((report["dual_ref_period"], report["dual_ref_policy"], report["anchor_qp"]), (4, "long", 92))
        self.assertEqual(self.calls[0][-6:], ["--anchor-qp", "92", "--dual-ref-period", "4", "--dual-ref-policy", "long"])
        bad = (("svt", ("--dual-ref-policy", "long")), ("svt", ("--dual-ref-period", "4")),
               ("svt", ("--motion-opt", "quarter", "--anchor-qp", "92")),
               ("svt", ("--motion-opt", "quarter", "--anchor-qp", "256", "--dual-ref-period", "4")),
               ("svt", ("--motion-opt", "quarter", "--dual-ref-period", "4", "--ref-period", "4")),
               ("aom", ("--dual-ref-period", "4")))
        for mode, flags in bad:
            with self.subTest(mode=mode, flags=flags), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                point.parse_args(self.argv(mode, tail=flags))

    def test_adaptive_dual_ref_cadence_is_opt_in_and_replays(self):
        flags = ("--motion-opt", "quarter", "--dual-ref-period", "4", "--dual-ref-policy", "block",
                 "--inter-fine", "rd")
        self.assertEqual(self.run_point("svt", out="adaptive", tail=flags + ("--dual-ref-cadence", "adaptive")), 0)
        report = self.read_result("adaptive")
        self.assertEqual(report["dual_ref_cadence"], "adaptive")
        self.assertEqual(report["inter_fine"], "rd")
        self.assertEqual(self.calls[0][-6:], ["--dual-ref-period", "4", "--dual-ref-policy", "block",
                                              "--dual-ref-cadence", "adaptive"])
        for label, tail in (("default", flags), ("fixed", flags + ("--dual-ref-cadence", "fixed"))):
            self.calls.clear()
            with self.subTest(label=label):
                self.assertEqual(self.run_point("svt", out=label, tail=tail), 0)
                self.assertNotIn("dual_ref_cadence", self.read_result(label))
                self.assertNotIn("--dual-ref-cadence", self.calls[0])
                self.assertEqual(self.calls[0][-4:], ["--dual-ref-period", "4", "--dual-ref-policy", "block"])

    def test_adaptive_dual_ref_cadence_rejects_wrong_profiles(self):
        base = ("--motion-opt", "quarter", "--dual-ref-cadence", "adaptive")
        wrong = (base, base + ("--dual-ref-period", "4"),
                 base + ("--dual-ref-period", "4", "--dual-ref-policy", "long"),
                 base + ("--dual-ref-policy", "block"),
                 base + ("--dual-ref-period", "2", "--dual-ref-policy", "block"),
                 base + ("--dual-ref-period", "8", "--dual-ref-policy", "block"),
                 base + ("--dual-ref-period", "4", "--dual-ref-policy", "block", "--inter-skip", "rd"))
        for flags in wrong:
            with self.subTest(flags=flags), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                point.parse_args(self.argv("svt", tail=flags))
        for value in ("fixed", "adaptive"):
            with self.subTest(non_svt=value), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                point.parse_args(self.argv("aom", tail=("--dual-ref-cadence", value)))

    def test_inter_tail_accepts_single_and_block_references(self):
        base = ("--motion-opt", "quarter", "--inter-tail", "rd")
        dual = ("--dual-ref-period", "4", "--dual-ref-policy", "block",
                "--dual-ref-cadence", "adaptive", "--inter-fine", "rd")
        for label, flags in (("single_tail", base), ("dual_tail", base + dual)):
            with self.subTest(label=label):
                self.calls.clear()
                self.assertEqual(self.run_point("svt", out=label, tail=flags), 0)
                report = self.read_result(label)
                self.assertEqual(report["status"], "PASS_FIXED_DECODE_SCORED")
                self.assertEqual(report["inter_tail"], "rd")
                self.assertEqual(report["inter_fine"], "rd" if label == "dual_tail" else "off")
                self.assertEqual(self.calls[0][-2:], ["--inter-tail", "rd"])
                self.assertEqual(report["commands"][0]["command"], self.calls[0])

    def test_inter_tail_off_preserves_historical_commands_and_schema(self):
        for label, flags in (("default_tail", ()), ("off_tail", ("--inter-tail", "off"))):
            with self.subTest(label=label):
                self.calls.clear()
                self.assertEqual(self.run_point("svt", out=label, tail=flags), 0)
                self.assertNotIn("inter_tail", self.read_result(label))
                self.assertNotIn("--inter-tail", self.calls[0])
                self.assertEqual(self.calls[0][-4:], ["--motion-opt", "off", "--preset", "4"])

    def test_inter_tail_rejects_unsupported_profiles(self):
        experiment = ("--inter-tail", "rd")
        quarter = ("--motion-opt", "quarter")
        dual = ("--dual-ref-period", "4")
        cases = (("svt", experiment), ("svt", experiment + ("--motion-opt", "sharp")),
                 ("svt", experiment + quarter + ("--inter-skip", "rd")),
                 ("svt", experiment + quarter + dual),
                 *(("svt", experiment + quarter + dual + ("--dual-ref-policy", policy))
                   for policy in ("auto", "last", "long")),
                 ("svt", ("--inter-tail", "pruned")), ("aom", experiment),
                 ("avm", ("--inter-tail", "off")))
        for mode, flags in cases:
            with self.subTest(mode=mode, flags=flags), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                point.parse_args(self.argv(mode, tail=flags))

    def test_inter_near_records_only_enabled_svt(self):
        common = ("--motion-opt", "quarter")
        variants = (("near_default", common, False),
                    ("near_off", common + ("--inter-near", "off"), False),
                    ("near_single", common + ("--inter-near", "rd"), True),
                    ("near_projected", common + ("--inter-near", "rd", "--dual-ref-period", "4",
                      "--dual-ref-policy", "block", "--inter-fine", "rd", "--inter-tail", "rd",
                      "--entropy-adapt", "on", "--cdf-inherit", "on"), True),
                    ("near_physical_long", common + ("--inter-near", "rd", "--dual-ref-period", "4",
                      "--dual-ref-policy", "long"), True))
        for label, flags, enabled in variants:
            with self.subTest(label=label):
                self.calls.clear()
                self.assertEqual(self.run_point("svt", out=label, tail=flags), 0)
                report = self.read_result(label)
                self.assertEqual(report["status"], "PASS_FIXED_DECODE_SCORED")
                self.assertEqual(report["commands"][0]["command"], self.calls[0])
                if enabled:
                    self.assertEqual(report["inter_near"], "rd")
                    i = self.calls[0].index("--inter-near")
                    self.assertEqual(self.calls[0][i + 1], "rd")
                else:
                    self.assertNotIn("inter_near", report)
                    self.assertNotIn("--inter-near", self.calls[0])

    def test_inter_near_rejects_unsupported_profiles(self):
        near = ("--inter-near", "rd")
        cases = (("svt", near), ("svt", near + ("--motion-opt", "sharp")),
                 ("svt", near + ("--motion-opt", "quarter", "--inter-skip", "rd")),
                 ("svt", ("--inter-near", "on")), ("aom-ld", near),
                 ("avm", ("--inter-near", "off")))
        for mode, flags in cases:
            with self.subTest(mode=mode, flags=flags), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                point.parse_args(self.argv(mode, tail=flags))

    def test_cdf_inherit_flags_only_enabled_for_adaptive_svt(self):
        common = ("--entropy-adapt", "on")
        for label, flags in (("default", common), ("off", common + ("--cdf-inherit", "off")),
                             ("on", common + ("--cdf-inherit", "on"))):
            with self.subTest(label=label):
                self.calls.clear()
                self.assertEqual(self.run_point("svt", out=label, tail=flags), 0)
                report = self.read_result(label)
                self.assertEqual(report["entropy_adapt"], "on")
                self.assertEqual(report["commands"][0]["command"], self.calls[0])
                if label == "on":
                    self.assertEqual(report["cdf_inherit"], "on")
                    self.assertEqual(self.calls[0][-4:], ["--entropy-adapt", "on", "--cdf-inherit", "on"])
                else:
                    self.assertNotIn("cdf_inherit", report)
                    self.assertNotIn("--cdf-inherit", self.calls[0])

    def test_cdf_inherit_rejects_nonadaptive_or_non_svt(self):
        flags = ("--cdf-inherit", "on")
        cases = (("svt", flags), ("svt", flags + ("--entropy-adapt", "off")),
                 ("svt", ("--cdf-inherit", "auto")), ("aom-ld", flags),
                 ("avm", ("--cdf-inherit", "off")))
        for mode, extra in cases:
            with self.subTest(mode=mode, flags=extra), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                point.parse_args(self.argv(mode, tail=extra))

    def test_metrics_must_cover_complete_display_order(self):
        self.bad_metric = True
        self.assertEqual(self.run_point("aom"), 1)
        report = self.read_result()
        self.assertEqual(report["status"], "FAIL")
        self.assertIn("unexpected VMAF display frame index", report["error"])
        self.assertNotIn("v1", report)

    def test_missing_pin_does_not_silently_substitute_oracle(self):
        args = self.argv("svt")[:-2]
        with patch.object(point.subprocess, "run") as fake, redirect_stdout(io.StringIO()):
            self.assertEqual(point.main(args), 1)
        fake.assert_not_called()
        self.assertIn(point.AVMDEC_SHA, self.read_result()["error"])


if __name__ == "__main__":
    unittest.main()
