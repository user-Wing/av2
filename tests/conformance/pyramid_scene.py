"""Check display order and independent decoding after an early pyramid KEY."""
from pathlib import Path
import json
import os
import struct
import subprocess
import sys
import tempfile

TOOLS = Path(__file__).resolve().parents[2] / "tools"
sys.path.insert(0, str(TOOLS))
from low_delay import video_profile
from m4_stream import obus


def check(encoder, decoder, profile, frames, cut, keyint=240, color=False, scd=None):
    width = height = 72
    frame_bytes = width * height * 3
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        source, stream, recon = (root / name for name in ("input.y4m", "video.obu", "recon.yuv"))
        with source.open("wb") as f:
            f.write(b"YUV4MPEG2 W72 H72 F24:1 Ip A0:0 C420p10\n")
            for i in range(frames + 1):
                # A persistent cut on a group boundary and a one-frame flash.
                base = 600 if (i >= cut) != (i == 33) else 160
                # Include holds inside a moving first group before the 32-frame boundary.
                if color:
                    base = 320
                y = [base + (4 * ((x + (0 if color and i < 990 else i // 3)) % 16) if (x // 8 + row // 8) % 2 else 0)
                     for row in range(height) for x in range(width)]
                f.write(b"FRAME\n" + struct.pack(f"<{len(y)}H", *y))
                u = 740 if color and ((i >= cut) != (i == 33)) else 512
                f.write(struct.pack("<H", u) * (width * height // 4))
                f.write(struct.pack("<H", 512) * (width * height // 4))
        subprocess.run([sys.executable, TOOLS / "low_delay.py", "--profile", profile,
                        "--encoder", encoder, "--input", source, "--output", stream,
                        "--export-recon", recon, "--frames", str(frames), "--qp", "128",
                        "--keyint", str(keyint), *(["--scd", str(scd)] if scd is not None else [])], check=True)
        data = stream.read_bytes()
        offsets, keys = [], []
        for kind, _, offset in obus(data):
            if kind == 2:
                offsets.append(offset)
            if kind == 1:
                keys.append(len(offsets) - 1)
        expected_keys = list(range(0, frames, keyint))
        if scd != 0 and cut < frames:
            expected_keys = [i for i in expected_keys if i < cut] + list(range(cut, frames, keyint))
        assert len(offsets) == frames and keys == expected_keys, (len(offsets), keys)
        expected = recon.read_bytes()
        assert len(expected) == frames * frame_bytes
        for i in keys:
            segment, decoded = root / "segment.obu", root / "decoded.yuv"
            segment.write_bytes(data[offsets[i]:])
            subprocess.run([decoder, "--rawvideo", "--output-bit-depth=10", "-o", decoded, segment],
                           check=True)
            assert decoded.read_bytes() == expected[i * frame_bytes:], i


def check_slow_change(encoder):
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        for moving in (False, True):
            source = root / "slow.y4m"
            with source.open("wb") as f:
                f.write(b"YUV4MPEG2 W64 H64 F24:1 Ip A0:0 C420p10\n")
                for i in range(17):
                    ramp = i if moving else min(i, 4)
                    # Three quarters of the grid change by one 10-bit unit per frame.
                    # The final difference averages 0.75 or 3.0 on the 8-bit scale.
                    y = [160 + 64 * (x // 8 % 2) + (ramp if x < 48 else 0)
                         for _ in range(64) for x in range(64)]
                    f.write(b"FRAME\n" + struct.pack("<4096H", *y) + struct.pack("<H", 512) * 2048)
            result = subprocess.run([sys.executable, TOOLS / "low_delay.py", "--profile", "pyramid-adaptive",
                                     "--encoder", encoder, "--input", source, "--output", root / "slow.obu",
                                     "--qp", "128"], check=True, stdout=subprocess.PIPE)
            assert (b"dual-ref frame=1 logical=1 d0=16 " in result.stdout) == moving


def check_palette_and_holds(encoder, decoder):
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        source, stream, recon = (root / name for name in ("pan.y4m", "pan.obu", "pan.yuv"))
        with source.open("wb") as f:
            f.write(b"YUV4MPEG2 W128 H72 F24:1 Ip A0:0 C420p10\n")
            for i in range(12):
                # Translating these stripes changes luma SAD while preserving regional histograms.
                row = [180 + 480*((x//4 + (i >= 8)) % 2) for x in range(128)]
                u = [720 if i >= 5 else 512] * (64*36)
                if 2 <= i < 5:
                    u[0] = 700
                f.write(b"FRAME\n" + struct.pack("<128H", *row)*72 + struct.pack("<2304H", *u))
                f.write(struct.pack("<H", 512)*2304)
        cmd, settings = video_profile("pyramid-animation", encoder, source, stream, 128, None, recon)
        env = {k: v for k, v in os.environ.items() if not k.startswith("SVT_AV2_")}
        env.update(settings, SVT_AV2_INTER_TRACE="1")
        proc = subprocess.run(cmd + ["--frames", "5"], check=True,
                              stderr=subprocess.PIPE, env=env)
        # An exact hold bypasses the P writer. A single changed chroma sample must reach RD.
        hints = [json.loads(line.split(b" ", 1)[1])["order_hint"] for line in proc.stderr.splitlines()
                 if line.startswith(b"SVT_AV2_INTER_TRACE ")]
        assert 1 not in hints and 2 in hints, hints
        subprocess.run(cmd, check=True, env=env)
        data = stream.read_bytes()
        units, keys = [], []
        for kind, _, offset in obus(data):
            if kind == 2:
                units.append(offset)
            elif kind == 1:
                keys.append(len(units)-1)
        assert keys == [0, 5] and len(units) == 12, (keys, len(units))
        assert [k for k, _, _ in obus(data[units[1]:units[2]])] == [2, 12]
        decoded = root / "decode.yuv"
        subprocess.run([decoder, "--rawvideo", "--output-bit-depth=10", "-o", decoded, stream], check=True)
        assert decoded.read_bytes() == recon.read_bytes()


if __name__ == "__main__":
    check(*sys.argv[1:], "pyramid-adaptive", 264, 17)
    check(*sys.argv[1:], "pyramid-long", 80, 68)
    check(*sys.argv[1:], "pyramid-animation", 1046, 17, 1025, color=True)
    check(*sys.argv[1:], "pyramid-animation", 165, 17, 161, color=True, scd=0)
    check(*sys.argv[1:], "pyramid-animation", 4, 10, 1, scd=0)
    check_slow_change(sys.argv[1])
    check_palette_and_holds(*sys.argv[1:])
