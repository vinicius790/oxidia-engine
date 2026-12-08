#!/usr/bin/env python3
"""Portable project CLI (v10.0.0). Run: python tools/dev.py check|test|build|demo|lint|stats|package."""
from pathlib import Path
import argparse, subprocess, zipfile

ROOT = Path(__file__).resolve().parents[1]
EXCLUDE = {".git", ".godot", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", "target", "node_modules", "dist", "build", "obj"}


def execute(args):
    subprocess.run(args, cwd=ROOT, check=True)


def cmd_stats():
    rs_files = sorted((ROOT / "src").rglob("*.rs"))
    test_files = sorted((ROOT / "tests").rglob("*.rs"))
    src_lines = sum(len(p.read_text(encoding="utf-8").splitlines()) for p in rs_files)
    tst_lines = sum(len(p.read_text(encoding="utf-8").splitlines()) for p in test_files)
    print(f"oxidia-engine v10.0.0 stats:")
    print(f"  src modules: {len(rs_files)} files ({src_lines} lines)")
    print(f"  test suites: {len(test_files)} files ({tst_lines} lines)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["check", "test", "build", "demo", "lint", "stats", "package"])
    args = parser.parse_args()

    if args.command == "stats":
        cmd_stats()
        return

    if args.command == "package":
        destination = ROOT / "dist" / (ROOT.name + ".zip")
        destination.parent.mkdir(exist_ok=True)
        with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as out:
            for path in sorted(ROOT.rglob("*")):
                parts = path.relative_to(ROOT).parts
                if not path.is_file() or path.is_symlink() or any(p in EXCLUDE for p in parts):
                    continue
                if path.suffix in {".pyc", ".pyo"}:
                    continue
                out.write(path, Path(ROOT.name) / path.relative_to(ROOT))
        print(destination)
        return

    if args.command == "check":
        execute(["cargo", "check", "--all-targets", "--locked"])
    elif args.command == "test":
        execute(["cargo", "test", "--locked"])
    elif args.command == "build":
        execute(["cargo", "build", "--release", "--locked"])
    elif args.command == "demo":
        execute(["cargo", "run", "--release", "--bin", "oxidia-demo", "--", "120", "output/demo_frame.png"])
    elif args.command == "lint":
        execute(["cargo", "fmt", "--all", "--", "--check"])
        execute(["cargo", "check", "--no-default-features", "--features", "core", "--locked"])
        execute(["cargo", "check", "--all-targets", "--all-features", "--locked"])
        execute(["cargo", "clippy", "--all-targets", "--all-features", "--", "-D", "warnings"])


if __name__ == "__main__":
    main()
