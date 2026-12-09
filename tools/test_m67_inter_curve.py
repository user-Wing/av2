import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest

import m67_inter_curve as curve


def test_aom_config():
    return {'mode': 'aom-ld', 'threads': 1, 'argv_except_output_and_q': (
        '--cpu-used=0 --end-usage=q --passes=1 --threads=1 --row-mt=0 --tile-columns=0 --tile-rows=0 '
        '--obu --bit-depth=10 --input-bit-depth=10 --limit=383 --good --lag-in-frames=0 --auto-alt-ref=0 '
        '--enable-fwd-kf=0 --kf-min-dist=383 --kf-max-dist=383 source.y4m').split()}


class AuditTests(unittest.TestCase):
    def test_formal_anchor_uses_actual_row_lookahead_and_gop(self):
        c = test_aom_config()
        self.assertTrue(curve.formal_aom_profile(c, 383))
        self.assertFalse(curve.formal_aom_profile(c, 514))
        for replace, value in (('--row-mt=0', '--row-mt=1'), ('--lag-in-frames=0', '--lag-in-frames=35'),
                               ('--threads=1', '--threads=4'), ('--kf-max-dist=383', '--kf-max-dist=240')):
            with self.subTest(replace=replace):
                c = test_aom_config()
                cmd = c['argv_except_output_and_q']
                cmd[cmd.index(replace)] = value
                self.assertFalse(curve.formal_aom_profile(c, 383))
        c = test_aom_config()
        c['argv_except_output_and_q'].insert(0, '--row-mt=1')
        self.assertFalse(curve.formal_aom_profile(c, 383))

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def create(self, mode, q, quality, size, *, source='a', kq=76, fixed=True):
        folder = self.root / f'{mode}-{q}'
        folder.mkdir()
        stream = folder / 'stream.obu'
        stream.write_bytes(bytes([q]) * size)
        if mode == 'svt':
            command = ['svt.exe', '--qp', str(q), '--output', str(stream), '--export-recon', str(folder/'i'),
                       '--key-qp', str(kq), 's.y4m']
        else:
            command = ['aom.exe', '--cpu-used=0', f'--cq-level={q}', '-o', str(stream), 's.y4m']
        row = dict(status=curve.PASS, mode=mode, q=q, bytes=size, v1=quality, neg=quality-1,
                   stream_sha256=curve.file_sha(stream), decoded_sha256='decoded', internal_sha256='decoded',
                   decoder_exact=fixed, decoded_bytes=3000, decoded_bytes_expected=3000,
                   source=dict(sha256=source, reference_sha256='abc', frames=5, width=16, height=16, fps='24/1',
                               bit_depth=10, pixel_format='yuv420p10le', frame_bytes=600),
                   input_sha256=source, frames=5, width=16, height=16, threads=1,
                   commands=[dict(stage='encode', command=command)],
                   models={'v1': {'sha256': 'v1'}, 'neg': {'sha256': 'neg'}},
                   tools={'encoder': {'sha256': mode}, 'decoder': {'sha256': curve.AVMDEC_SHA},
                          'vmaf': {'sha256': 'm'}})
        p = folder / 'result.json'
        p.write_text(json.dumps(row), encoding='utf-8')
        return p

    def run_curve(self, s, a):
        out = self.root / 'curve.json'
        argv = ['--svt', *map(str, s), '--aom', *map(str, a), '--out', str(out)]
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
            code = curve.main(argv)
        return code, json.loads(out.read_text()) if out.exists() else None, err.getvalue()

    def test_requires_bracket_and_five_interior_scores(self):
        s = self.create('svt', 97, 94.0, 100)
        a = self.create('aom-ld', 45, 95.0, 20)
        code, r, _ = self.run_curve([s], [a])
        self.assertEqual(code, 0)
        self.assertEqual(r['status'], 'INSUFFICIENT_BRACKETED_POINTS')
        self.assertIsNone(r['measured_common_v1'])
        self.assertNotIn('comparisons', r)

    def test_rejects_mixing_policies_even_on_same_source(self):
        s = self.create('svt', 97, 94.0, 100, kq=88)
        t = self.create('svt', 95, 95.0, 120)
        a = self.create('aom-ld', 45, 95.0, 20)
        code, r, err = self.run_curve([s, t], [a])
        self.assertEqual((code, r), (1, None))
        self.assertIn('mixed', err)

    def test_rejects_mixing_sources_and_tampering(self):
        s = self.create('svt', 97, 94.0, 100, source='b')
        a = self.create('aom-ld', 45, 95.0, 20)
        self.assertIn('different input', self.run_curve([s], [a])[2])
        (s.parent/'stream.obu').write_bytes(bytes([95])*100)
        self.assertIn('actual stream differs', self.run_curve([s], [a])[2])

    def test_requires_fixed_decoder_exactness(self):
        s = self.create('svt', 97, 94.0, 100, fixed=False)
        a = self.create('aom-ld', 45, 95.0, 20)
        self.assertIn('lacks exact fixed-AVM', self.run_curve([s], [a])[2])

    @unittest.skipUnless(importlib.util.find_spec('numpy') and importlib.util.find_spec('scipy'), 'curve math optional')
    def test_all_four_curve_results_use_measured_brackets(self):
        v1s = [92.8, 93.2, 94, 95, 96, 96.8, 97.2]
        sizes = [10, 20, 30, 40, 50, 60, 70]
        s = [self.create('svt', 112-i, v, n*3) for i, (v, n) in enumerate(zip(v1s, sizes))]
        a = [self.create('aom-ld', 50-i, v, n) for i, (v, n) in enumerate(zip(v1s, sizes))]
        code, r, err = self.run_curve(s, a)
        self.assertEqual(code, 0, err)
        self.assertEqual(r['status'], 'CURVES_EVALUATED_NO_EXTRAPOLATION')
        self.assertEqual(len(r['comparisons']), 4)
        for result in r['comparisons'].values():
            self.assertTrue(result['full_coverage'])
            self.assertAlmostEqual(result['mean_ratio'], 3)


if __name__ == '__main__':
    unittest.main()
