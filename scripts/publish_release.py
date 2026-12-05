#!/usr/bin/env python3
"""Explicitly publish a verified archive to lemonade-sdk/vllm-omni (never overwrite)."""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

from build_bundle import ROOT, fail, read_json, release_tag, run, sha256

REPO = "lemonade-sdk/vllm-omni"


def qualification_notes(qual, manifest, tag, *, skip_qualification=False):
    if qual.get("schema") != 1 or qual.get("tag") != tag or qual.get("archive_sha256") != manifest["archive_sha256"]:
        fail("Missing matching qualification report")
    if skip_qualification:
        if qual.get("status") != "skipped":
            fail("Explicit skip requires a matching skipped qualification report; never bypass a failed GPU test")
        return "GPU qualification: skipped. This archive was NOT GPU-qualified; packaging and archive integrity checks only. Not AMD-qualified Omni."
    if qual.get("status") != "pass" or qual.get("gpu", {}).get("arch", "").split(":")[0] != "gfx1151":
        fail("Missing matching passing gfx1151 smoke report")
    if qual.get("model") != "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign" or not re.fullmatch(r"[a-f0-9]{40}", qual.get("revision") or ""):
        fail("Publishing requires smoke test against pinned upstream Qwen3-TTS snapshot")
    return "GPU qualification: gfx1151 Qwen3-TTS smoke test passed. See qualification-report.json. Not AMD-qualified Omni."


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle", type=Path)
    p.add_argument("--publish", action="store_true", help="actually create and publish a GitHub prerelease")
    p.add_argument("--skip-qualification", action="store_true", help="explicitly publish a verified but GPU-unqualified prerelease")
    args = p.parse_args()
    directory = args.bundle.resolve()
    manifest = read_json(directory / "manifest.json")
    qual = read_json(directory / "qualification-report.json")
    pins = read_json(ROOT / "pins.json")
    lock = read_json(ROOT / "locks/current.json")
    tag = release_tag(pins)
    if manifest["tag"] != tag or manifest["pins"] != pins or manifest["lock"] != lock:
        fail("Archive differs from reviewed pins and dependency lock")
    notes = qualification_notes(qual, manifest, tag, skip_qualification=args.skip_qualification)
    commit = run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture=True).strip()
    if run(["git", "-C", ROOT, "status", "--porcelain"], capture=True).strip() or manifest.get("packaging_source") != {"commit": commit, "dirty": False}:
        fail("Build from a clean committed checkout before publishing")
    run(["sha256sum", "--check", "SHA256SUMS"], cwd=directory)
    assets = [directory / n for n in manifest["assets"]]
    for a in assets:
        if a.parent != directory or sha256(a) != manifest["assets"][a.name]: fail(f"Asset hash mismatch: {a}")
    assets += [directory / n for n in ("manifest.json", "wheel-lock.json", "SHA256SUMS", "qualification-report.json")]
    print(f"Ready: {REPO} / {tag}, {len(assets)} assets, commit {commit}")
    print(notes)
    if not args.publish:
        print("Dry run; no GitHub changes. Pass --publish only after reviewing the archive and report.")
        return
    # Public repository; check the target branch and tag using its canonical URL,
    # not a possibly unrelated local remote. Do not treat network errors as absence.
    url = f"https://github.com/{REPO}.git"
    head = run(["git", "ls-remote", url, "refs/heads/main"], capture=True).split()
    if not head or head[0] != commit: fail("Publish only the clean commit currently on remote main")
    if run(["git", "ls-remote", url, f"refs/tags/{tag}"], capture=True).strip(): fail("Tag already exists; bump revision")
    run(["gh", "release", "create", tag, "--repo", REPO, "--target", commit, "--draft", "--prerelease", "--title", tag,
         "--notes", "Experimental Lemonade packaging of AMD portable vLLM plus vLLM-Omni.\n\n" + notes])
    run(["gh", "release", "upload", tag, "--repo", REPO, *assets])
    run(["gh", "release", "edit", tag, "--repo", REPO, "--draft=false", "--prerelease", "--latest=false"])
    print("Published prerelease. Existing releases and tags were not modified.")

if __name__ == "__main__":
    try: main()
    except (RuntimeError, OSError, ValueError, KeyError, subprocess.CalledProcessError) as e:
        print(f"ERROR: {e}",file=sys.stderr); sys.exit(1)
