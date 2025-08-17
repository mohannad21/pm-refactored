#!/usr/bin/env python3
"""
Concatenate all .py files in a project into a single file and also include all
.yaml/.yml config files under a specific directory.

- Recursively walks the project directory for .py files.
- Skips directories listed in --exclude-dirs.
- Additionally, collects all YAML files under --yaml-dir (default: projects/TURBOFAN/configs).
- Writes a header with the file's relative path before each file's content.
"""

import argparse
import os
from datetime import datetime

def find_python_files(root, exclude_dirs):
    root = os.path.abspath(root)
    for dirpath, dirnames, filenames in os.walk(root):
        # prune excluded dirs in-place (by dir name)
        dirnames[:] = [d for d in dirnames if d not in exclude_dirs]
        for fname in sorted(filenames):
            if fname.endswith(".py"):
                yield os.path.join(dirpath, fname)

def find_yaml_files(yaml_root):
    if not yaml_root:
        return
    yaml_root = os.path.abspath(yaml_root)
    if not os.path.isdir(yaml_root):
        return
    for dirpath, _dirnames, filenames in os.walk(yaml_root):
        for fname in sorted(filenames):
            fn_low = fname.lower()
            if fn_low.endswith(".yaml") or fn_low.endswith(".yml"):
                yield os.path.join(dirpath, fname)

def dump_files(root, output, exclude_dirs, yaml_dir):
    root_abs = os.path.abspath(root)

    py_files = sorted(find_python_files(root_abs, exclude_dirs))
    yaml_base = os.path.abspath(os.path.join(root_abs, yaml_dir)) if yaml_dir else None
    yaml_files = sorted(find_yaml_files(yaml_base) or [])

    all_files = py_files + yaml_files

    with open(output, "w", encoding="utf-8", errors="replace") as out:
        out.write("# Project Implementation Dump\n")
        out.write(f"# Root: {root_abs}\n")
        out.write(f"# Generated: {datetime.now().isoformat(timespec='seconds')}\n")
        out.write(f"# Files included: {len(all_files)} (python={len(py_files)}, yaml={len(yaml_files)})\n")
        out.write("# Excluded directories: " + ", ".join(sorted(exclude_dirs)) + "\n")
        out.write(f"# YAML config dir: {yaml_dir or '(none)'}\n\n")

        for path in all_files:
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

    return all_files

def main():
    parser = argparse.ArgumentParser(description="Create a single file with all Python implementations and selected YAML configs.")
    parser.add_argument("--root", default=".", help="Project root to scan (default: current directory).")
    parser.add_argument("--output", default="all_implementations.txt", help="Output file path (default: all_implementations.txt).")
    parser.add_argument(
        "--exclude-dirs",
        nargs="*",
        default=["venv", ".venv", "legacy", "projects\\TURBOFAN\\datasets"],
        help="Directory names to exclude by name (default: venv .venv legacy projects\\TURBOFAN\\datasets).",
    )
    parser.add_argument(
        "--yaml-dir",
        default=os.path.join("projects", "TURBOFAN", "configs"),
        help="Directory containing YAML configs to include (default: projects/TURBOFAN/configs).",
    )
    args = parser.parse_args()

    files = dump_files(args.root, args.output, set(args.exclude_dirs), args.yaml_dir)
    print(f"Done. Wrote {len(files)} file(s) to: {os.path.abspath(args.output)}")

if __name__ == "__main__":
    main()
