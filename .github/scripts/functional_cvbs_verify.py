"""Command-line tests for analysis/cvbs_verify.py on incomplete captures.

Ported from the 8.0 functional lane (tests/functional/test_cvbs_verify_cli.py):
a capture without its .meta must fail with the CVBS VERIFY: FAIL line and
create no .meta, and a missing capture must fail by name without creating
anything.

Usage: functional_cvbs_verify.py <python> <cvbs_verify.py> <out-dir>
"""

import pathlib
import subprocess
import sys


def verify(py, verifier, path):
    return subprocess.run(
        [str(py), str(verifier), str(path)], capture_output=True, text=True
    )


def main():
    if len(sys.argv) != 4:
        raise SystemExit(
            "usage: functional_cvbs_verify.py <python> <cvbs_verify.py> <out-dir>"
        )
    py, verifier, outdir = sys.argv[1:4]
    work = pathlib.Path(outdir)
    work.mkdir(parents=True, exist_ok=True)

    plain = work / "no-meta"
    plain.mkdir()
    capture = plain / "x.cvbs"
    capture.write_bytes(bytes(1024))
    result = verify(py, verifier, capture)
    if result.returncode != 1:
        raise SystemExit(f"missing-.meta verify exit {result.returncode}, expected 1")
    if "CVBS VERIFY: FAIL" not in result.stdout:
        raise SystemExit("missing-.meta verify did not print CVBS VERIFY: FAIL")
    if "Traceback" in result.stderr:
        raise SystemExit(f"missing-.meta verify raised:\n{result.stderr}")
    names = sorted(p.name for p in plain.iterdir())
    if names != ["x.cvbs"]:
        raise SystemExit(f"missing-.meta verify created files: {names}")

    missing_dir = work / "missing"
    missing_dir.mkdir()
    result = verify(py, verifier, missing_dir / "absent.cvbs")
    if result.returncode != 1:
        raise SystemExit(f"missing-capture verify exit {result.returncode}, expected 1")
    if "[FAIL] absent.cvbs present" not in result.stdout:
        raise SystemExit("missing-capture verify did not fail by capture name")
    if list(missing_dir.iterdir()):
        raise SystemExit("missing-capture verify created files")

    print("  [ok] cvbs_verify CLI failure paths")


if __name__ == "__main__":
    main()
