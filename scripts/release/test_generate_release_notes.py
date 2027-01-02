#!/usr/bin/env python3
"""Tests for generate_release_notes.py:  python3 -m unittest scripts/release/test_generate_release_notes.py"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import generate_release_notes as notes  # noqa: E402

VERSION = "0.8.0"
ASSETS = {
    f"ld-decode-windows_{VERSION}_x86_64_setup.exe": 6 * 1024 ** 2,
    f"ld-decode-windows_{VERSION}_x86_64.zip": 5 * 1024 ** 2,
    f"ld-decode-windows_{VERSION}_arm64_setup.exe": 6 * 1024 ** 2,
    f"ld-decode-windows_{VERSION}_arm64.zip": 5 * 1024 ** 2,
    f"ld-decode-linux_{VERSION}_amd64.deb": 9 * 1024 ** 2,
    f"ld-decode-linux_{VERSION}_arm64.deb": 8 * 1024 ** 2,
    f"ld-decode-linux_{VERSION}_x86_64.AppImage": 12 * 1024 ** 2,
    f"ld-decode-linux_{VERSION}_arm64.AppImage": 11 * 1024 ** 2,
    f"ld-decode-linux_{VERSION}_x86_64.tar.gz": 25 * 1024 ** 2,
    f"ld-decode-linux_{VERSION}_arm64.tar.gz": 23 * 1024 ** 2,
    f"ld-decode-macos_{VERSION}_x86_64.dmg": 7 * 1024 ** 2,
    f"ld-decode-macos_{VERSION}_arm64.dmg": 6 * 1024 ** 2,
    f"ld-decode-macos_{VERSION}_x86_64.tar.gz": 7 * 1024 ** 2,
    f"ld-decode-macos_{VERSION}_arm64.tar.gz": 6 * 1024 ** 2,
    "SHA256SUMS.txt": 1500,
}


def git(cwd: str, *args: str) -> str:
    env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@example.invalid",
               GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@example.invalid")
    return subprocess.run(["git", *args], cwd=cwd, env=env, check=True, capture_output=True, text=True).stdout


class Classify(unittest.TestCase):
    def test_prefixes(self):
        self.assertEqual(notes.classify("decode: pipeline PAL CVBS field preparation"), "Decoder")
        self.assertEqual(notes.classify("fix: pin AMD rsqrtss estimate"), "Fixes")
        self.assertEqual(notes.classify("cli(windows): close outputs"), "Command line")
        self.assertEqual(notes.classify("ci!: pin Windows runner"), "CI and tests")
        self.assertEqual(notes.classify("docs: correct README options"), "Documentation")
        self.assertEqual(notes.classify("update: SHA-256 check"), "Updates and packaging")
        self.assertEqual(notes.classify("Codebuff tidy-up without prefix"), "Other")
        self.assertEqual(notes.clean_subject("ci: x [skip ci]"), "ci: x")


class Downloads(unittest.TestCase):
    def test_table(self):
        text = notes.render_downloads("o/r", "v0.8.0", ASSETS, "ARM note.")
        base = "https://github.com/o/r/releases/download/v0.8.0"
        self.assertIn("| | x86_64 (Intel / AMD) | ARM64 |", text)
        self.assertIn(f"| Windows installer | [setup.exe]({base}/ld-decode-windows_0.8.0_x86_64_setup.exe) · 6 MB | "
                      f"[setup.exe]({base}/ld-decode-windows_0.8.0_arm64_setup.exe) · 6 MB |", text)
        self.assertIn(f"| Linux .deb (Debian / Ubuntu) | [.deb]({base}/ld-decode-linux_0.8.0_amd64.deb) · 9 MB |", text)
        self.assertIn(f"| Linux portable | [.tar.gz]({base}/ld-decode-linux_0.8.0_x86_64.tar.gz) · 25 MB |", text)
        self.assertIn(f"| macOS | [.dmg]({base}/ld-decode-macos_0.8.0_x86_64.dmg) · 7 MB |", text)
        self.assertIn("- ARM note.", text)
        self.assertIn("[decode-orc](https://github.com/decode-orc/decode-orc)", text)
        self.assertIn("- `ld-decode-gui` is a window for `ld-decode`", text)
        self.assertIn("Linux ARM64 window and .deb need glibc 2.38", text)
        self.assertIn(f"[SHA256SUMS.txt]({base}/SHA256SUMS.txt)", text)
        # A Windows zip must not land in the installer row, nor a macOS tar.gz in Linux's.
        self.assertEqual(text.count("_x86_64.zip"), 1)
        self.assertEqual(text.count("ld-decode-macos_0.8.0_x86_64.tar.gz"), 1)

    def test_missing_arm_cell_and_no_arm_note(self):
        only_x86 = {k: v for k, v in ASSETS.items() if "arm64" not in k}
        text = notes.render_downloads("o/r", "v0.8.0", only_x86, "ARM note.")
        self.assertIn("· 6 MB | — |", text)
        self.assertNotIn("ARM note.", text)
        self.assertNotIn("glibc 2.38", text)
        self.assertEqual(notes.render_downloads("o/r", "v0.8.0", {}, "x"), "")


class FromGit(unittest.TestCase):
    def test_full_notes(self):
        with tempfile.TemporaryDirectory() as repo:
            git(repo, "init", "-q", "-b", "main")
            git(repo, "commit", "-q", "--allow-empty", "-m", "decode: first")
            git(repo, "tag", "v0.7.0")
            for msg in ["fix: a bug", "ci: build ARM64 [skip ci]", "update: add ld-decode-update", "tidy"]:
                git(repo, "commit", "-q", "--allow-empty", "-m", msg)
            os.makedirs(os.path.join(repo, "docs", "release-notes"))
            with open(os.path.join(repo, "docs", "release-notes", "v0.8.0.md"), "w") as f:
                f.write("Packages for every platform.\n")
            git(repo, "add", ".")
            git(repo, "commit", "-q", "-m", "docs: notes for v0.8.0")
            git(repo, "tag", "v0.8.0")
            api = "## What's Changed\n* x\n\n## New Contributors\n* @a made their first contribution in #1\n\n**Full Changelog**: u\n"
            text = notes.build_notes("o/r", "v0.8.0", "v0.7.0", api, ASSETS, cwd=repo)
        order = [text.index(h) for h in ("## Downloads", "## Highlights", "## What's Changed",
                                          "## New Contributors", "**Full Changelog**")]
        self.assertEqual(order, sorted(order))
        self.assertIn("Packages for every platform.", text)
        self.assertIn("### Fixes\n- fix: a bug (`", text)
        self.assertIn("### CI and tests\n- ci: build ARM64 (`", text)
        self.assertNotIn("[skip ci]", text)
        self.assertIn("### Updates and packaging\n- update: add ld-decode-update (`", text)
        self.assertIn("### Other\n- tidy (`", text)
        self.assertNotIn("decode: first", text)
        self.assertEqual(text.count("**Full Changelog**"), 1)
        self.assertTrue(text.rstrip().endswith("**Full Changelog**: https://github.com/o/r/compare/v0.7.0...v0.8.0"))


if __name__ == "__main__":
    unittest.main()
