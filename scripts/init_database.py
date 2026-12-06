#!/usr/bin/env python
"""Create the QuantDeck SQLite schema.

Usage::

    python scripts/init_database.py            # create schema in DATABASE_PATH
    python scripts/init_database.py --reset    # delete the database file first

Safe to run repeatedly: the DDL is ``CREATE TABLE IF NOT EXISTS``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import Config  # noqa: E402
from app.database.connection import Database  # noqa: E402
from app.database.schema import SCHEMA_VERSION, create_schema, get_schema_version  # noqa: E402
from app.errors import ConfigError, QuantDeckError  # noqa: E402
from app.logging_config import configure_logging  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Create the QuantDeck SQLite schema.")
    parser.add_argument("--env-file", default=None, help="Path to the dotenv file")
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete the existing database file (and WAL sidecars) before creating the schema",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        config = Config.load(args.env_file)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return ConfigError.exit_code

    configure_logging(config.log_level_name, config.log_path, secrets=config.secrets(), force=True)

    path = config.database_path
    if args.reset:
        removed = []
        for candidate in (path, Path(f"{path}-wal"), Path(f"{path}-shm")):
            if candidate.exists():
                candidate.unlink()
                removed.append(candidate.name)
        print(f"Removed: {', '.join(removed) if removed else '(nothing to remove)'}")

    try:
        with Database(path) as db:
            create_schema(db)
            tables = db.table_names()
            integrity = db.integrity_check()
            version = get_schema_version(db) or SCHEMA_VERSION
    except QuantDeckError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return exc.exit_code

    print(f"Database:       {path}")
    print(f"Schema version: {version}")
    print(f"Tables:         {', '.join(tables)}")
    print(f"Integrity:      {integrity}")
    print("Database ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
