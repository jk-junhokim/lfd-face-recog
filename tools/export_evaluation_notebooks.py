#!/usr/bin/env python3
"""Convert evaluation notebooks into executable Python scripts."""

from pathlib import Path
import sys
import argparse

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from release_tools.notebook_export import notebook_to_script


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-root",
        default=str(REPO_ROOT / "experiments"),
        help="Root folder containing experiment notebooks to convert.",
    )
    parser.add_argument(
        "--output-root",
        default=str(REPO_ROOT / "experiments" / "scripts_generated"),
        help="Destination root for converted Python scripts.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    repo_root = REPO_ROOT
    source_root = Path(args.source_root).resolve()
    script_root = Path(args.output_root).resolve()

    if not source_root.exists():
        print("Source root does not exist: {}".format(source_root))
        return

    converted = []
    for nb_path in sorted(source_root.rglob("*.ipynb")):
        rel = nb_path.relative_to(source_root)
        script_path = script_root / rel.with_suffix(".py")
        notebook_to_script(nb_path, script_path)
        converted.append((nb_path, script_path))

    print("Converted {} notebooks.".format(len(converted)))
    for nb_path, script_path in converted:
        print("- {} -> {}".format(nb_path.relative_to(repo_root), script_path.relative_to(repo_root)))


if __name__ == "__main__":
    main()
