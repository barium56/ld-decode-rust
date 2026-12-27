#!/usr/bin/env bash
# VITS conformance sweep ported from the ld-decode 8.0 reference CI
# (cmake_modules/LdDecodeTests.cmake, label "vits"): the 19 radius cuts and
# the two whole captures judged against testdata/vits-manifest.json and
# analysis/vits_known_deviations.toml, the five cuts judged with the
# --calibration_frames 10 pass, and the EFM quality gates that ride on the
# CVBS decodes. Every capture runs even after a failure so the workflow
# summary and report artefacts are complete.
#
# Usage: bash .github/scripts/vits.sh <ld-decode> <testdata-dir> <out-dir> <python>
set -euo pipefail

BIN="${1:?usage: vits.sh <ld-decode> <testdata-dir> <out-dir> <python>}"
TESTDATA="${2:?usage: vits.sh <ld-decode> <testdata-dir> <out-dir> <python>}"
OUT="${3:?usage: vits.sh <ld-decode> <testdata-dir> <out-dir> <python>}"
PY="${4:-python3}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ANALYSIS="$ROOT/analysis"
cd "$ROOT"
rm -rf "$OUT"
mkdir -p "$OUT/calibrated"

for f in "$TESTDATA/vits-manifest.json" \
         "$TESTDATA/ntsc/ggv-ntsc-mb-v2800.ldf" \
         "$TESTDATA/ntsc/ve-monitor.ldf"; do
  if [ ! -f "$f" ]; then
    echo "Missing testdata file: $f" >&2
    exit 1
  fi
done

FAILURES=0

fail() {
  echo "FAIL $*" >&2
  FAILURES=$((FAILURES + 1))
}

vits_case() {
  local label="$1" system="$2" capture="$3" outbase="$4" known="$5"; shift 5
  local safe="${outbase#"$OUT"/}"
  safe="${safe//\//-}"
  local -a sysflag=()
  if [ "$system" = "PAL" ]; then
    sysflag=(--PAL)
  fi
  if [ ! -f "$capture" ]; then
    fail "decode-$label: missing capture $capture"
    return 0
  fi
  if ! "$BIN" --cvbs "${sysflag[@]}" --exact-speculation "$@" \
      "$capture" "$outbase" >"$OUT/$safe.decode.log" 2>&1; then
    fail "decode-$label (log: $OUT/$safe.decode.log)"
    tail -n 20 "$OUT/$safe.decode.log" >&2 || true
    return 0
  fi
  echo "  [ok] decode-$label"
  if ! "$PY" "$ANALYSIS/vits_conformance.py" "$outbase.cvbs" \
      --manifest "$TESTDATA/vits-manifest.json" \
      --known-deviations "$ANALYSIS/$known" \
      --json "$outbase.conformance.json" \
      >"$OUT/$safe.conformance.log" 2>&1; then
    fail "conformance-$label"
    tail -n 30 "$OUT/$safe.conformance.log" >&2 || true
    return 0
  fi
  if ! grep -qE "VITS CONFORMANCE: (PASS|SKIPPED)" "$OUT/$safe.conformance.log"; then
    fail "conformance-$label: missing PASS/SKIPPED line"
    tail -n 30 "$OUT/$safe.conformance.log" >&2 || true
    return 0
  fi
  echo "  [ok] conformance-$label"
}

efm_case() {
  local label="$1" min_sync="$2" min_588="$3" min_t="$4"
  if [ ! -f "$OUT/$label.efm" ]; then
    fail "efm-quality-$label: missing $OUT/$label.efm"
    return 0
  fi
  if ! "$PY" "$ANALYSIS/efm_quality.py" "$OUT/$label.efm" --packed \
      --min-sync-rate "$min_sync" --min-frame-588 "$min_588" \
      --max-invalid-t 0 --min-t-values "$min_t" \
      --json "$OUT/$label.efm-quality.json" \
      >"$OUT/$label.efm-quality.log" 2>&1; then
    fail "efm-quality-$label"
    tail -n 20 "$OUT/$label.efm-quality.log" >&2 || true
    return 0
  fi
  if ! grep -q "EFM QUALITY: PASS" "$OUT/$label.efm-quality.log"; then
    fail "efm-quality-$label: missing PASS line"
    return 0
  fi
  echo "  [ok] efm-quality-$label"
}

echo "== VITS conformance: radius cuts =="
NTSC_CUTS="
ggv1069-side1-inner
ggv1069-side1-middle
ggv1069-side1-outer
ggv1069-side1-ldv4300d-inner
ggv1069-side1-ldv4300d-middle
ggv1069-side1-ldv4300d-outer
dolby-surround-side1-inner
dolby-surround-side1-middle
dolby-surround-side1-outer
"
PAL_CUTS="
ggv1011-side1-inner
ggv1011-side1-middle
ggv1011-side1-outer
domesday-ds2-community-north-inner
domesday-ds2-community-north-middle
domesday-ds2-community-north-outer
domesday-ds1-community-north-outer
industrial-lv-side1-inner
industrial-lv-side1-middle
industrial-lv-side1-outer
"
for label in $NTSC_CUTS; do
  vits_case "$label" NTSC "$TESTDATA/radius/$label.ldf" "$OUT/$label" \
    vits_known_deviations.toml
done
for label in $PAL_CUTS; do
  vits_case "$label" PAL "$TESTDATA/radius/$label.ldf" "$OUT/$label" \
    vits_known_deviations.toml
done

echo "== VITS conformance: whole captures =="
vits_case ggv-ntsc-mb-v2800 NTSC "$TESTDATA/ntsc/ggv-ntsc-mb-v2800.ldf" \
  "$OUT/ggv-ntsc-mb-v2800" vits_known_deviations.toml
vits_case ve-monitor NTSC "$TESTDATA/ntsc/ve-monitor.ldf" \
  "$OUT/ve-monitor" vits_known_deviations.toml

echo "== EFM quality on VITS captures =="
efm_case ve-monitor 0.998 0.995 2610000
efm_case dolby-surround-side1-inner 0.998 0.994 594000
efm_case dolby-surround-side1-middle 0.998 0.995 564000
efm_case dolby-surround-side1-outer 0.998 0.995 594000
efm_case domesday-ds2-community-north-inner 0.999 0.995 891000
efm_case domesday-ds2-community-north-middle 0.999 0.995 1034000

echo "== VITS conformance: calibrated decodes =="
for label in dolby-surround-side1-inner dolby-surround-side1-outer \
             ggv1069-side1-inner; do
  vits_case "$label" NTSC "$TESTDATA/radius/$label.ldf" \
    "$OUT/calibrated/$label" vits_known_deviations_calibrated.toml \
    --calibration_frames 10
done
for label in domesday-ds2-community-north-middle ggv1011-side1-inner; do
  vits_case "$label" PAL "$TESTDATA/radius/$label.ldf" \
    "$OUT/calibrated/$label" vits_known_deviations_calibrated.toml \
    --calibration_frames 10
done

if [ "$FAILURES" -ne 0 ]; then
  echo "VITS conformance sweep: $FAILURES failure(s)." >&2
  exit 1
fi
echo "VITS conformance sweep passed."
