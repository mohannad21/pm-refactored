#!/usr/bin/env python3
"""
Concatenate all .py files in a project into a single file.

- Recursively walks the project directory.
- Skips 'venv' and '.venv' directories.
- Includes only files ending with '.py'.
- Writes a header with the file's relative path before each file's content.
"""

import argparse
import os
from datetime import datetime

def find_python_files(root, exclude_dirs):
    root = os.path.abspath(root)
    for dirpath, dirnames, filenames in os.walk(root):
        # prune excluded dirs in-place
        dirnames[:] = [d for d in dirnames if d not in exclude_dirs]
        for fname in sorted(filenames):
            if fname.endswith(".py"):
                yield os.path.join(dirpath, fname)

def dump_files(root, output, exclude_dirs):
    files = sorted(find_python_files(root, exclude_dirs))
    root_abs = os.path.abspath(root)
    with open(output, "w", encoding="utf-8", errors="replace") as out:
        out.write("# Project Implementation Dump\n")
        out.write(f"# Root: {root_abs}\n")
        out.write(f"# Generated: {datetime.now().isoformat(timespec='seconds')}\n")
        out.write(f"# Files included: {len(files)}\n")
        out.write("# Excluded directories: " + ", ".join(exclude_dirs) + "\n\n")

        for path in files:
            rel = os.path.relpath(path, root_abs)
            out.write("\n" + "=" * 80 + "\n")
            out.write(f"# FILE: {rel}\n")
            out.write("=" * 80 + "\n")
            try:
                with open(path, "r", encoding="utf-8", errors="replace") as src:
                    out.write(src.read())
                    if not out.tell() or not out.seek:  # harmless guard
                        pass
            except Exception as e:
                out.write(f"\n# [ERROR] Could not read file: {e}\n")

    return files

def main():
    parser = argparse.ArgumentParser(description="Create a single file with all Python implementations in a project.")
    parser.add_argument("--root", default=".", help="Project root to scan (default: current directory).")
    parser.add_argument("--output", default="all_implementations.txt", help="Output file path (default: all_implementations.txt).")
    parser.add_argument(
        "--exclude-dirs",
        nargs="*",
        default=["venv", ".venv", "legacy"],
        help="Directory names to exclude (default: venv .venv).",
    )
    args = parser.parse_args()

    files = dump_files(args.root, args.output, set(args.exclude_dirs))
    print(f"Done. Wrote {len(files)} file(s) to: {os.path.abspath(args.output)}")

if __name__ == "__main__":
    main()
