"""End-to-end AC3-RF decode, ported from the 8.0 functional lane.

Synthesises a complete NTSC LD signal carrying an AC3 QPSK subcarrier, writes
it as a raw 16-bit capture and runs ld-decode --AC3 over it. Checks the
.ac3sym symbols against the transmitted sequence and that the per-field
ac3_symbols counts in .tbc.db account for the whole .ac3sym file.

Usage: functional_ac3.py <ld-decode> <out-dir>
"""

import pathlib
import sqlite3
import subprocess
import sys

import numpy as np

SAMPLE_RATE = 40e6
HALFLINE_US = 63.55555555555555 / 2
HALFLINES_PER_FIELD = 525
IRE0_HZ = 8100000.0
HZ_IRE = 1700000 / 140.0
SYNC_IRE = -40.0
BLACK_IRE = 7.5
HSYNC_US = 4.7
EQ_US = 2.3
VSYNC_US = 27.1
NUM_PULSES = 6
QPSK_AMPLITUDE = 0.15
AC3_CARRIER_HZ = 2.88e6
AC3_SYMBOL_RATE = 288e3


def dqpsk_modulate(symbols, sample_rate, amplitude, carrier_freq, symbol_rate):
    """Inverse of the AC3-RF demodulator's DQPSK mapping (tests/ac3_signals.py)."""
    phase_step = {0: 0.0, 1: -np.pi / 2, 2: np.pi / 2, 3: np.pi}
    phases = np.cumsum([phase_step[s] for s in symbols])
    n_samples = int(len(symbols) * sample_rate / symbol_rate)
    t = np.arange(n_samples)
    symbol_index = (t * symbol_rate / sample_rate).astype(int)
    return (
        amplitude * np.cos(2 * np.pi * carrier_freq / sample_rate * t + phases[symbol_index])
    ).astype(np.float32)


def build_field_ire():
    total = int(round(HALFLINES_PER_FIELD * HALFLINE_US * SAMPLE_RATE / 1e6))
    ire = np.full(total, BLACK_IRE, dtype=np.float64)

    def punch(start_us, dur_us):
        start = int(round(start_us * SAMPLE_RATE / 1e6))
        end = int(round((start_us + dur_us) * SAMPLE_RATE / 1e6))
        ire[start : min(end, total)] = SYNC_IRE

    for halfline in range(HALFLINES_PER_FIELD):
        t = halfline * HALFLINE_US
        if halfline < NUM_PULSES:
            punch(t, EQ_US)
        elif halfline < 2 * NUM_PULSES:
            punch(t, VSYNC_US)
        elif halfline < 3 * NUM_PULSES:
            punch(t, EQ_US)
        elif (halfline - 3 * NUM_PULSES) % 2 == 0:
            punch(t, HSYNC_US)
    return ire


def synthesize_disc_rf(n_fields, rng):
    ire = np.tile(build_field_ire(), n_fields)
    video = np.cos(np.cumsum(2 * np.pi * (IRE0_HZ + ire * HZ_IRE) / SAMPLE_RATE))
    n_symbols = int(np.ceil(len(video) * AC3_SYMBOL_RATE / SAMPLE_RATE))
    symbols = rng.integers(0, 4, n_symbols, dtype=np.uint8)
    qpsk = dqpsk_modulate(
        symbols,
        SAMPLE_RATE,
        amplitude=QPSK_AMPLITUDE,
        carrier_freq=AC3_CARRIER_HZ,
        symbol_rate=AC3_SYMBOL_RATE,
    )
    n = min(len(video), len(qpsk))
    combined = video[:n] + qpsk[:n]
    combined *= 0.8 / np.max(np.abs(combined))
    return (combined * 32767).astype(np.int16), symbols


def find_and_compare(tx, rx, probe_start=500, probe_len=64):
    probe = tx[probe_start : probe_start + probe_len]
    rx_bytes = rx.tobytes()
    pos = rx_bytes.find(probe.tobytes())
    if pos < 0:
        raise SystemExit("transmitted probe sequence not found in demodulated output")
    tx_tail = tx[probe_start:]
    rx_tail = rx[pos : pos + len(tx_tail)]
    n = min(len(tx_tail), len(rx_tail))
    if n <= 1000:
        raise SystemExit(f"only {n} symbols overlap")
    return float(np.mean(tx_tail[:n] == rx_tail[:n]))


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: functional_ac3.py <ld-decode> <out-dir>")
    bin_path, outdir = sys.argv[1:3]
    work = pathlib.Path(outdir)
    work.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(1234)
    samples, tx = synthesize_disc_rf(10, rng)
    rf_path = work / "ac3-synthetic.s16"
    samples.tofile(rf_path)
    out_base = work / "ac3-synthetic"

    result = subprocess.run(
        [str(bin_path), "--tbc", "--AC3", str(rf_path), str(out_base)],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise SystemExit(
            f"ld-decode --AC3 failed (exit {result.returncode}):\n"
            f"{result.stderr[-2000:]}\n{result.stdout[-2000:]}"
        )

    rx = np.fromfile(str(out_base) + ".ac3sym", np.uint8)
    if len(rx) == 0:
        raise SystemExit("no symbols were written")
    unique = set(np.unique(rx).tolist())
    if not unique <= {0, 1, 2, 3}:
        raise SystemExit(f"symbols out of range: {sorted(unique)}")

    match_rate = find_and_compare(rx, tx)
    if not match_rate > 0.99:
        raise SystemExit(f"symbol match rate {match_rate}")

    with sqlite3.connect(str(out_base) + ".tbc.db") as conn:
        counts = [
            row[0]
            for row in conn.execute(
                "SELECT ac3_symbols FROM field_record ORDER BY field_id"
            )
        ]
    if len(counts) <= 1:
        raise SystemExit("expected more than one field to be decoded")
    if not all(count > 0 for count in counts):
        raise SystemExit(f"field with no symbols: {counts}")
    if sum(counts) != len(rx):
        raise SystemExit(
            f"per-field counts sum to {sum(counts)}, but .ac3sym holds {len(rx)} symbols"
        )
    print(
        f"  [ok] AC3 end-to-end ({len(rx)} symbols, match {match_rate:.4f}, "
        f"{len(counts)} fields)"
    )


if __name__ == "__main__":
    main()
