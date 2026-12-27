"""Raw input-format coverage ported from the 8.0 functional lane.

Takes a 4M-sample slice of testdata/ntsc/ve-snw-cut.ldf, writes it in all
seven raw sample formats, then runs ld-decode on each. The .s16, .raw and .lds
decodes must be byte-identical in .tbc/.pcm/.efm; .r30 stores the same signal
at 1/64 amplitude, so its .tbc/.pcm must match while .efm is allowed to differ
(its slice values scale with the input). The loader's exact values and
unaligned/partial-group reads for every format are covered natively by
reader.rs's `raw_formats_roundtrip_including_unaligned_reads` test.

Usage: functional_input_formats.py <ld-decode> <testdata-dir> <out-dir>
"""

import pathlib
import subprocess
import sys

import numpy as np

N_SAMPLES = 3_999_996


def pack_lds(u10):
    """Pack 10-bit samples into the DdD .lds layout (4 samples in 5 bytes)."""
    u = u10.astype(np.uint16)
    assert len(u) % 4 == 0
    out = np.zeros(len(u) // 4 * 5, dtype=np.uint8)
    out[0::5] = u[0::4] >> 2
    out[1::5] = ((u[0::4] & 0x03) << 6) | (u[1::4] >> 4)
    out[2::5] = ((u[1::4] & 0x0F) << 4) | (u[2::4] >> 6)
    out[3::5] = ((u[2::4] & 0x3F) << 2) | (u[3::4] >> 8)
    out[4::5] = u[3::4] & 0xFF
    return out.tobytes()


def pack_r30(u10):
    """Pack 10-bit samples into .r30 (3 samples per little-endian 32-bit word)."""
    u = u10.astype(np.uint32)
    assert len(u) % 3 == 0
    words = u[0::3] | (u[1::3] << 10) | (u[2::3] << 20)
    return words.astype("<u4").tobytes()


def read_source_samples(ldf_path):
    """Decode the first N_SAMPLES samples of the .ldf capture with ffmpeg."""
    result = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(ldf_path),
            "-f",
            "s16le",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            "-",
        ],
        capture_output=True,
        check=True,
    )
    pcm = np.frombuffer(result.stdout, dtype="<i2")
    if len(pcm) < N_SAMPLES:
        raise SystemExit(f"ffmpeg decoded only {len(pcm)} samples from {ldf_path}")
    return pcm[:N_SAMPLES].copy()


def run_decode(bin_path, rf_path, out_base):
    result = subprocess.run(
        [str(bin_path), "--tbc", str(rf_path), str(out_base)],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise SystemExit(
            f"ld-decode failed on {rf_path} (exit {result.returncode}):\n"
            f"{result.stderr[-2000:]}\n{result.stdout[-2000:]}"
        )


def main():
    if len(sys.argv) != 4:
        raise SystemExit(
            "usage: functional_input_formats.py <ld-decode> <testdata-dir> <out-dir>"
        )
    bin_path, testdata, outdir = sys.argv[1:4]
    source_ldf = pathlib.Path(testdata) / "ntsc" / "ve-snw-cut.ldf"
    work = pathlib.Path(outdir)
    work.mkdir(parents=True, exist_ok=True)

    src = read_source_samples(source_ldf).astype(np.int16)
    if not np.all(src.astype(np.int32) % 64 == 0):
        raise SystemExit("source is not 10-bit clean")
    u10 = ((src.astype(np.int32) >> 6) + 512).astype(np.uint16)
    if u10.min() < 0 or u10.max() > 1023:
        raise SystemExit("source 10-bit samples out of range")

    def write(ext, payload):
        path = work / f"conv.{ext}"
        path.write_bytes(payload)
        return path

    files = {
        "s16": write("s16", src.astype("<i2").tobytes()),
        "raw": write("raw", src.astype("<i2").tobytes()),
        "u16": write("u16", (src.astype(np.int32) + 32768).astype("<u2").tobytes()),
        "u8": write("u8", (u10 >> 2).astype(np.uint8).tobytes()),
        "rf": write(
            "rf",
            (src.astype(np.float32) / 32768.0).astype("<f4").tobytes(),
        ),
        "lds": write("lds", pack_lds(u10)),
        "r30": write("r30", pack_r30(u10)),
    }

    outputs = {}
    for ext, path in files.items():
        out_base = work / f"dec-{ext}"
        run_decode(bin_path, path, out_base)
        outputs[ext] = {
            k: (work / f"dec-{ext}.{k}").read_bytes() for k in ("tbc", "pcm", "efm")
        }
        if not outputs[ext]["tbc"]:
            raise SystemExit(f".{ext} decode wrote no video")

    for k in ("tbc", "pcm", "efm"):
        for ext in ("raw", "lds"):
            if outputs[ext][k] != outputs["s16"][k]:
                raise SystemExit(f".{ext} decode .{k} differs from .s16 decode")
    for k in ("tbc", "pcm"):
        if outputs["r30"][k] != outputs["s16"][k]:
            raise SystemExit(f".r30 decode .{k} differs from .s16 decode")

    print("  [ok] input formats (7 decodes; s16/raw/lds identity, r30 tbc/pcm)")


if __name__ == "__main__":
    main()
