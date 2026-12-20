"""Build (or rebuild) the vector index from the documents folder.

Usage:
    python ingest.py
    python ingest.py --docs-dir path/to/folder
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Index company documents for the Employee Knowledge Assistant.")
    parser.add_argument("--docs-dir", type=Path, help="Folder with documents (default: DOCS_DIR from .env)")
    args = parser.parse_args()
    if args.docs_dir:
        os.environ["DOCS_DIR"] = str(args.docs_dir.resolve())

    from src.config import get_settings
    from src.ingestion import run_ingestion
    from src.logger import setup_logging

    settings = get_settings()
    setup_logging(settings.log_level, settings.log_file)

    try:
        report = run_ingestion(settings)
    except (FileNotFoundError, ValueError) as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1

    print("\n=== Ingestion complete ===")
    print(f"Files indexed : {len(report.files_loaded)}")
    for name in report.files_loaded:
        print(f"   - {name}")
    print(f"Chunks        : {report.chunk_count}")
    print(f"Time          : {report.seconds:.1f}s")
    print(f"Index folder  : {settings.vector_db_dir}")
    if report.skipped:
        print(f"Skipped (unsupported format): {', '.join(report.skipped)}")
    if report.errors:
        print("Files with errors:")
        for err in report.errors:
            print(f"   - {err.file}: {err.reason}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
