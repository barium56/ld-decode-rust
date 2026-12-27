#!/usr/bin/env bash
# Functional lane ported from the ld-decode 8.0 reference CI
# (cmake_modules/LdDecodeTests.cmake, labels "functional" minus the VITS
# sweep): decode real testdata captures, check serial/threaded byte identity,
# CVBS format conformance and verifier failure paths, VITS identification/
# conformance, EFM quality, calibrated-decode identity, raw input formats and
# the synthetic AC3 decode.
#
# Usage: bash .github/scripts/functional.sh <ld-decode> <testdata-dir> <out-dir> <python>
#
# The testdata tree is the reference's ld-decode-testdata-ci checkout. The
# Python interpreter needs numpy (scipy_venv.sh provides one).
#
# Not ported from the reference lane: differential_phase.py pattern checks
# (they import Python lddecode.metrics), cvbs_orc_roundtrip.py (skips without
# an external orc-cli) and tests of the unported ld-cut/ld-compress/ld-lds
# tools.
set -euo pipefail

BIN="${1:?usage: functional.sh <ld-decode> <testdata-dir> <out-dir> <python>}"
TESTDATA="${2:?usage: functional.sh <ld-decode> <testdata-dir> <out-dir> <python>}"
OUT="${3:?usage: functional.sh <ld-decode> <testdata-dir> <out-dir> <python>}"
PY="${4:-python3}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ANALYSIS="$ROOT/analysis"
cd "$ROOT"
rm -rf "$OUT"
mkdir -p "$OUT/calibrated"

for f in "$TESTDATA/ntsc/ve-snw-cut.ldf" "$TESTDATA/pal/ggv-mb-1khz.ldf" \
         "$TESTDATA/pal/jason-testpattern.ldf" "$TESTDATA/ntsc/issue176.ldf"; do
  if [ ! -f "$f" ]; then
    echo "Missing testdata capture: $f" >&2
    exit 1
  fi
done

decode() {
  local name="$1"; shift
  if ! "$BIN" "$@" >"$OUT/$name.stdout" 2>"$OUT/$name.stderr"; then
    echo "FAIL decode-$name" >&2
    tail -n 40 "$OUT/$name.stderr" "$OUT/$name.stdout" >&2 || true
    exit 1
  fi
  echo "  [ok] decode-$name"
}

decode_env() {
  local name="$1" assignment="$2"; shift 2
  if ! env "$assignment" "$BIN" "$@" >"$OUT/$name.stdout" 2>"$OUT/$name.stderr"; then
    echo "FAIL decode-$name" >&2
    tail -n 40 "$OUT/$name.stderr" "$OUT/$name.stdout" >&2 || true
    exit 1
  fi
  echo "  [ok] decode-$name"
}

require_file() {
  if [ ! -s "$1" ]; then
    echo "FAIL: missing or empty output $1" >&2
    exit 1
  fi
}

compare_outputs() {
  local label="$1" a="$2" b="$3"; shift 3
  local ext
  for ext in "$@"; do
    if [ ! -f "$a.$ext" ] || [ ! -f "$b.$ext" ]; then
      echo "FAIL compare-$label-$ext: missing $a.$ext or $b.$ext" >&2
      exit 1
    fi
    if ! cmp -s "$a.$ext" "$b.$ext"; then
      echo "FAIL compare-$label-$ext: $a.$ext differs from $b.$ext" >&2
      exit 1
    fi
  done
  echo "  [ok] compare-$label ($*)"
}

analyze() {
  local name="$1" pattern="$2"; shift 2
  if ! "$@" >"$OUT/$name.stdout" 2>"$OUT/$name.stderr"; then
    echo "FAIL $name" >&2
    tail -n 40 "$OUT/$name.stderr" "$OUT/$name.stdout" >&2 || true
    exit 1
  fi
  if [ -n "$pattern" ] && ! grep -qE -- "$pattern" "$OUT/$name.stdout"; then
    echo "FAIL $name: output does not match /$pattern/" >&2
    tail -n 40 "$OUT/$name.stdout" >&2 || true
    exit 1
  fi
  echo "  [ok] $name"
}

echo "== decode contracts =="
decode ntsc-basic --tbc -t 1 "$TESTDATA/ntsc/ve-snw-cut.ldf" "$OUT/ntsc-basic"
decode pal-basic --tbc -t 1 --PAL "$TESTDATA/pal/ggv-mb-1khz.ldf" "$OUT/pal-basic"
decode ntsc-parallel --tbc -t 8 --exact-speculation \
  "$TESTDATA/ntsc/ve-snw-cut.ldf" "$OUT/ntsc-parallel"
decode pal-parallel --tbc -t 8 --PAL --exact-speculation \
  "$TESTDATA/pal/ggv-mb-1khz.ldf" "$OUT/pal-parallel"
compare_outputs ntsc-parallel "$OUT/ntsc-parallel" "$OUT/ntsc-basic" tbc pcm efm
compare_outputs pal-parallel "$OUT/pal-parallel" "$OUT/pal-basic" tbc pcm efm

decode ntsc-cvbs --cvbs -l 6 "$TESTDATA/ntsc/ve-snw-cut.ldf" "$OUT/ntsc-cvbs"
require_file "$OUT/ntsc-cvbs.cvbs"
analyze verify-ntsc-cvbs "CVBS VERIFY: PASS" \
  "$PY" "$ANALYSIS/cvbs_verify.py" "$OUT/ntsc-cvbs.cvbs"
analyze identify-ntsc-vits "line +19 +ntsc-virs-field1" \
  "$PY" "$ANALYSIS/vits_identify.py" "$OUT/ntsc-cvbs.cvbs"
analyze conformance-ntsc-vits "VITS CONFORMANCE: PASS" \
  "$PY" "$ANALYSIS/vits_conformance.py" "$OUT/ntsc-cvbs.cvbs" \
  --known-deviations "$ANALYSIS/vits_known_deviations.toml" \
  --json "$OUT/ntsc-cvbs.conformance.json"
analyze efm-quality-ntsc-cvbs "EFM QUALITY: PASS" \
  "$PY" "$ANALYSIS/efm_quality.py" "$OUT/ntsc-cvbs.efm" --packed \
  --min-sync-rate 0.999 --min-frame-588 0.995 --max-invalid-t 0 \
  --min-t-values 178000 --json "$OUT/ntsc-cvbs.efm-quality.json"

decode pal-cvbs --cvbs --PAL -l 6 -t 1 "$TESTDATA/pal/ggv-mb-1khz.ldf" "$OUT/pal-cvbs"
require_file "$OUT/pal-cvbs.cvbs"
analyze verify-pal-cvbs "CVBS VERIFY: PASS" \
  "$PY" "$ANALYSIS/cvbs_verify.py" "$OUT/pal-cvbs.cvbs"
analyze identify-pal-vits "line +13 +pal-multiburst-field1" \
  "$PY" "$ANALYSIS/vits_identify.py" "$OUT/pal-cvbs.cvbs"
analyze conformance-pal-vits "VITS CONFORMANCE: PASS" \
  "$PY" "$ANALYSIS/vits_conformance.py" "$OUT/pal-cvbs.cvbs" \
  --known-deviations "$ANALYSIS/vits_known_deviations.toml" \
  --json "$OUT/pal-cvbs.conformance.json"
decode pal-cvbs-parallel --cvbs --PAL -l 6 -t 8 --exact-speculation \
  "$TESTDATA/pal/ggv-mb-1khz.ldf" "$OUT/pal-cvbs-parallel"
compare_outputs pal-cvbs-parallel "$OUT/pal-cvbs-parallel" "$OUT/pal-cvbs" \
  cvbs meta efm
if ! cmp -s "$OUT/pal-cvbs-parallel_audio_0.wav" "$OUT/pal-cvbs_audio_0.wav"; then
  echo "FAIL compare-pal-cvbs-parallel-audio" >&2
  exit 1
fi
echo "  [ok] compare-pal-cvbs-parallel (audio)"

echo "== EFM quality =="
analyze efm-quality-ntsc-basic "EFM QUALITY: PASS" \
  "$PY" "$ANALYSIS/efm_quality.py" "$OUT/ntsc-basic.efm" \
  --min-sync-rate 0.999 --min-frame-588 0.997 --max-invalid-t 0 \
  --min-t-values 860000 --json "$OUT/ntsc-basic.efm-quality.json"

decode_env jason-testpattern LDDECODE_EFM_EMITCONF=1 --tbc --PAL \
  "$TESTDATA/pal/jason-testpattern.ldf" "$OUT/jason-testpattern"
analyze efm-quality-jason-testpattern "EFM QUALITY: PASS" \
  "$PY" "$ANALYSIS/efm_quality.py" "$OUT/jason-testpattern.efm" --packed \
  --min-sync-rate 0.999 --min-frame-588 0.999 --max-invalid-t 0 \
  --min-t-values 143000 --json "$OUT/jason-testpattern.efm-quality.json"

decode issue176 --tbc "$TESTDATA/ntsc/issue176.ldf" "$OUT/issue176"
analyze efm-quality-issue176 "EFM QUALITY: PASS" \
  "$PY" "$ANALYSIS/efm_quality.py" "$OUT/issue176.efm" \
  --min-sync-rate 0.999 --min-frame-588 0.999 --max-invalid-t 0 \
  --min-t-values 116000 --json "$OUT/issue176.efm-quality.json"

decode_env jason-pll LDDECODE_EFM_EMITCONF=1 --tbc --PAL --efm_demod pll -t 1 \
  "$TESTDATA/pal/jason-testpattern.ldf" "$OUT/jason-pll"
analyze efm-quality-jason-pll "EFM QUALITY: PASS" \
  "$PY" "$ANALYSIS/efm_quality.py" "$OUT/jason-pll.efm" --packed \
  --min-sync-rate 0.999 --min-frame-588 0.999 --max-invalid-t 0 \
  --min-t-values 143000 --json "$OUT/jason-pll.efm-quality.json"
decode_env jason-pll-parallel LDDECODE_EFM_EMITCONF=1 --tbc --PAL \
  --efm_demod pll -t 4 --exact-speculation \
  "$TESTDATA/pal/jason-testpattern.ldf" "$OUT/jason-pll-parallel"
compare_outputs jason-pll-parallel "$OUT/jason-pll-parallel" "$OUT/jason-pll" efm

echo "== calibrated decode =="
decode calibrated/ntsc-serial --tbc -t 1 --calibration_frames 10 \
  "$TESTDATA/ntsc/ve-snw-cut.ldf" "$OUT/calibrated/ntsc-serial"
decode calibrated/ntsc-parallel --tbc -t 8 --exact-speculation \
  --calibration_frames 10 "$TESTDATA/ntsc/ve-snw-cut.ldf" \
  "$OUT/calibrated/ntsc-parallel"
compare_outputs ntsc-calibrated-parallel \
  "$OUT/calibrated/ntsc-parallel" "$OUT/calibrated/ntsc-serial" tbc pcm efm

echo "== input formats, AC3 and verifier CLI =="
"$PY" "$ROOT/.github/scripts/functional_input_formats.py" "$BIN" "$TESTDATA" \
  "$OUT/input-formats"
"$PY" "$ROOT/.github/scripts/functional_ac3.py" "$BIN" "$OUT/ac3"
"$PY" "$ROOT/.github/scripts/functional_cvbs_verify.py" "$PY" \
  "$ANALYSIS/cvbs_verify.py" "$OUT/cvbs-verify-cli"

echo "Functional tests passed."
