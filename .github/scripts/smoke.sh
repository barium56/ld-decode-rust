#!/usr/bin/env bash
# Shared end-to-end smoke test for the decoder, used by every CI job on both
# Windows (git-bash) and Linux. The only platform difference is the binary
# name, which the caller passes as $1.
#
# Usage: bash .github/scripts/smoke.sh target/release/ld-decode[.exe]
#
# This is NOT the parity gate (that is b3sum 4/4 against the reference decodes,
# which needs the capture files and hours of runtime). It proves the binary
# starts, parses its arguments, runs the reader/no-signal/writer paths to
# completion through the default CVBS format and the legacy TBC format, and
# exits cleanly.
set -euo pipefail

BIN="${1:?usage: smoke.sh <path to ld-decode binary>}"
WORK="${2:-smoke}"

if [ ! -f "$BIN" ]; then
  echo "No decoder binary at $BIN" >&2
  exit 1
fi

rm -rf "$WORK"
mkdir -p "$WORK"

"$BIN" --help > "$WORK/help.txt"
grep -q -- "--start" "$WORK/help.txt"
grep -q -- "--threads" "$WORK/help.txt"

# One second of zero samples. Nothing decodes, but the reader, the no-signal
# recovery path and the default CVBS writer (.cvbs/.meta/log) must still run to
# completion and exit cleanly. 8.0 emits no .tbc.json, and a zero-frame decode
# leaves no audio or EFM sidecars.
head -c 40000000 /dev/zero > "$WORK/zeros.s16"
"$BIN" -t 4 -l 4 "$WORK/zeros.s16" "$WORK/out"

for ext in cvbs meta log; do
  if [ ! -f "$WORK/out.$ext" ]; then
    echo "Missing output: $WORK/out.$ext" >&2
    ls -la "$WORK"
    exit 1
  fi
done
for ext in efm efm.meta dropouts.meta tbc tbc.db pcm tbc.json; do
  if [ -e "$WORK/out.$ext" ]; then
    echo "Unexpected output on a zero-field CVBS decode: $WORK/out.$ext" >&2
    ls -la "$WORK"
    exit 1
  fi
done
grep -q "Decode finished" "$WORK/out.log"

# Legacy TBC mode still exercises the .tbc/.pcm/.efm/.tbc.db writers on the
# same zero-sample input, and another zero-field run must leave no .tbc.json.
"$BIN" --tbc -t 4 -l 4 "$WORK/zeros.s16" "$WORK/legacy"
for ext in tbc pcm efm tbc.db log; do
  if [ ! -f "$WORK/legacy.$ext" ]; then
    echo "Missing output: $WORK/legacy.$ext" >&2
    ls -la "$WORK"
    exit 1
  fi
done
if [ -e "$WORK/legacy.tbc.json" ]; then
  echo "Unexpected .tbc.json after a zero-field decode: $WORK/legacy.tbc.json" >&2
  exit 1
fi
grep -q "Decode finished" "$WORK/legacy.log"

# Container sniffing for `.ldf`. The extension normally carries Ogg-wrapped
# FLAC (what the Domesday Duplicator writes), but the Python reference decodes
# these inputs with PyAV, which detects the container itself -- so a bare FLAC
# stream under `.ldf` has to decode too, instead of failing with "No Ogg
# capture pattern found". (ffmpeg is the same decoder the `.flac` path spawns.)
ffmpeg -v error -y -f s16le -ar 40000 -ac 1 -i "$WORK/zeros.s16" \
  -c:a flac -f flac "$WORK/zeros.ldf"
cp "$WORK/zeros.ldf" "$WORK/zeros.flac"
"$BIN" -t 4 -l 4 "$WORK/zeros.ldf" "$WORK/ldf"
"$BIN" -t 4 -l 4 "$WORK/zeros.flac" "$WORK/flac"
cmp "$WORK/flac.cvbs" "$WORK/ldf.cvbs"
cmp "$WORK/flac.meta" "$WORK/ldf.meta"

# Ogg-wrapped FLAC must still take the Ogg path.
ffmpeg -v error -y -f s16le -ar 40000 -ac 1 -i "$WORK/zeros.s16" \
  -c:a flac -compression_level 6 -f ogg "$WORK/ogg.ldf"
"$BIN" -t 4 -l 4 "$WORK/ogg.ldf" "$WORK/ogg"
for ext in cvbs meta log; do
  if [ ! -f "$WORK/ogg.$ext" ]; then
    echo "Missing output: $WORK/ogg.$ext" >&2
    exit 1
  fi
done

# A file that is not FLAC at all fails on the sniffing message.
head -c 100000 /dev/urandom > "$WORK/junk.ldf"
if "$BIN" -t 4 -l 4 "$WORK/junk.ldf" "$WORK/junk" > /dev/null 2> "$WORK/junk.err"; then
  echo "junk.ldf unexpectedly decoded" >&2
  exit 1
fi
grep -q "no FLAC capture found" "$WORK/junk.err"

# `-` streams the picture to stdout in TBC format: the bytes must match the
# file writer's exactly, no sidecar files may appear, and the console log must
# move to stderr.
"$BIN" -t 4 -l 4 "$WORK/zeros.s16" - > "$WORK/pipe.tbc" 2> "$WORK/pipe.err"
cmp "$WORK/legacy.tbc" "$WORK/pipe.tbc"
if compgen -G "$WORK/-.*" > /dev/null; then
  echo "Pipe mode created sidecar files:" >&2
  compgen -G "$WORK/-.*"
  exit 1
fi
grep -q "streaming the .tbc picture to stdout" "$WORK/pipe.err"

echo "Smoke test outputs:"
ls -la "$WORK"
echo "Smoke test OK: $BIN"
