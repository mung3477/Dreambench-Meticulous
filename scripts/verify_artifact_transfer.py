#!/usr/bin/env python3
"""Verify an artifact transfer from the H100 server.

Three independent checks, any of which can be run alone:

  1. --manifest <file>   Verify sha256 checksums (sha256sum format:
                         "<hash>  <path>"). Paths are resolved relative to
                         --manifest-root (default: the manifest's directory,
                         else this repo's root).
  2. --expect [p1,p2,...]  Check that the expected experiment artifacts exist
                         under the data root (default:
                         /dataset/woosung/Dreambench-Meticulous, overridable
                         with --data-root; falls back to this repo if that
                         path is absent). Levels:
                           p1 = stress-test caches + ratings + include list
                           p2 = spatial patch-swap / sdg-swap / overlay outputs
                           p3 = DreamBench-plus dataset + SimpleTuner clone
  3. --tests             Run the CPU-only unit tests (stress-test builders and
                         scripts/RL) to prove the code side works post-transfer.

Exit code is 0 only if every requested check passes.
"""

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = Path("/dataset/woosung/Dreambench-Meticulous")

# Expected artifacts, relative to the data root unless prefixed with "repo:".
# Entries ending with "/" must exist and be non-empty; "*..." are globs that
# must match at least one entry.
EXPECTED = {
    "p1": [
        "outputs/bbox_crop_eval/stress-test/",
        "outputs/bbox_crop_eval/stress-test-fullpool/flux-klein/cache_original.json",
        "repo:rating/stress-test/",
        "repo:rating/stress-test-fullpool/",
        "repo:scripts/evaluation/log/net-correct-include.json",
        "repo:outputs/human-agreed-stress_2026-11-16/",
    ],
    "p2": [
        "outputs/spatial-patch-swap*2026-11-15/",
        "outputs/sdg-spatial-swap*2026-11-15/",
        "outputs/bbox_overlay_eval/",
    ],
    "p3": [
        # DreamBench-plus lives at its own root; checked via --dbplus-root.
        # SimpleTuner is re-clonable, so it is reported but not fatal.
    ],
}


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def check_manifest(manifest: Path, root: Path):
    print(f"\n=== Manifest check: {manifest} (root: {root}) ===")
    ok = missing = bad = 0
    for lineno, line in enumerate(manifest.read_text().splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            print(f"  [SKIP] line {lineno}: unparseable: {line[:80]}")
            continue
        want_hash, raw_path = parts
        raw_path = raw_path.lstrip("*")  # binary-mode marker
        p = Path(raw_path)
        p = p if p.is_absolute() else root / p
        if not p.exists():
            print(f"  [MISS] {p}")
            missing += 1
            continue
        got = sha256_of(p)
        if got == want_hash:
            ok += 1
        else:
            print(f"  [BAD ] {p}\n         want {want_hash}\n         got  {got}")
            bad += 1
    print(f"  result: {ok} ok, {missing} missing, {bad} checksum-mismatch")
    return missing == 0 and bad == 0


def resolve_data_root(explicit: Optional[Path]) -> Path:
    if explicit:
        return explicit
    if DEFAULT_DATA_ROOT.exists():
        return DEFAULT_DATA_ROOT
    return REPO_ROOT


def check_expected(levels, data_root: Path, dbplus_root: Optional[Path]):
    print(f"\n=== Expected-artifact check (data root: {data_root}) ===")
    all_ok = True
    for level in levels:
        for entry in EXPECTED.get(level, []):
            repo_relative = entry.startswith("repo:")
            rel = entry[5:] if repo_relative else entry
            base = REPO_ROOT if repo_relative else data_root
            if "*" in rel:
                matches = list(base.glob(rel.rstrip("/")))
                good = bool(matches)
                shown = matches[0] if matches else rel
            else:
                p = base / rel.rstrip("/")
                good = p.exists() and (not rel.endswith("/") or any(p.iterdir()))
                shown = p
            status = "OK  " if good else "MISS"
            if not good:
                all_ok = False
            print(f"  [{status}] ({level}) {shown}")
    # p3 extras
    if "p3" in levels:
        st = REPO_ROOT / "scripts/RL/SimpleTuner"
        if st.exists():
            print(f"  [OK  ] (p3) {st} (clone present)")
        else:
            print(f"  [INFO] (p3) {st} absent — re-clonable at bghira/SimpleTuner @ 3f8891ba")
        if dbplus_root:
            good = Path(dbplus_root).exists()
            if not good:
                all_ok = False
            print(f"  [{'OK  ' if good else 'MISS'}] (p3) DreamBench-plus root: {dbplus_root}")
        else:
            print("  [INFO] (p3) DreamBench-plus not checked (pass --dbplus-root)")
    return all_ok


def pick_python():
    """Prefer a repo venv (>=3.10 for zip(strict=...)); fall back to sys.executable."""
    for venv in (".venv-build-dataset", ".venv-niihau-11112", ".venv-vllm"):
        candidate = REPO_ROOT / venv / "bin" / "python"
        if candidate.exists():
            return str(candidate)
    return sys.executable


def run_tests():
    print("\n=== CPU-only unit tests ===")
    py = pick_python()
    print(f"  interpreter: {py}")
    ok = True
    suites = [
        ("stress-test", ["-m", "unittest", "discover", "-s", "scripts/evaluation/stress-test", "-p", "test_*.py"]),
        ("RL", ["-m", "unittest", "discover", "-s", "scripts/RL", "-p", "test_*.py"]),
    ]
    for name, args in suites:
        r = subprocess.run([py, *args], cwd=REPO_ROOT,
                           capture_output=True, text=True)
        tail = (r.stderr or r.stdout).strip().splitlines()
        summary = tail[-1] if tail else "(no output)"
        good = r.returncode == 0
        ok = ok and good
        print(f"  [{'OK  ' if good else 'FAIL'}] {name}: {summary}")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, help="sha256sum-format manifest to verify")
    ap.add_argument("--manifest-root", type=Path, default=None,
                    help="base dir for relative manifest paths (default: manifest dir, else repo root)")
    ap.add_argument("--expect", type=str, default="",
                    help="comma-separated levels to check: p1,p2,p3 (empty = skip)")
    ap.add_argument("--data-root", type=Path, default=None,
                    help=f"data root for expected artifacts (default: {DEFAULT_DATA_ROOT} if present, else repo root)")
    ap.add_argument("--dbplus-root", type=Path, default=None,
                    help="DreamBench-plus dataset root (checked when level p3 requested)")
    ap.add_argument("--tests", action="store_true", help="run CPU-only unit tests")
    args = ap.parse_args()

    results = {}
    if args.manifest:
        root = args.manifest_root or args.manifest.parent or REPO_ROOT
        results["manifest"] = check_manifest(args.manifest, root)
    levels = [s.strip() for s in args.expect.split(",") if s.strip()]
    if levels:
        bad = [l for l in levels if l not in EXPECTED]
        if bad:
            ap.error(f"unknown level(s): {bad}; choose from {sorted(EXPECTED)}")
        results["expected"] = check_expected(levels, resolve_data_root(args.data_root), args.dbplus_root)
    if args.tests:
        results["tests"] = run_tests()

    if not results:
        ap.error("nothing to do: pass --manifest, --expect, and/or --tests")

    print("\n=== SUMMARY ===")
    for name, ok in results.items():
        print(f"  {name:10s}: {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if all(results.values()) else 1)


if __name__ == "__main__":
    main()