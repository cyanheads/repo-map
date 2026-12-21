"""Manages the cache for LLM responses."""

import logging
import os
import sqlite3
from pathlib import Path

from repo_map.untrusted import require_regular_file

logger = logging.getLogger(__name__)

CACHE_FILE_NAME = ".repo-map-cache.db"


class CacheError(RuntimeError):
    """Raised when the repository cache cannot be used."""


def cache_error(repo_root: str, exc: Exception) -> CacheError:
    """Describe a failure of a repository's cache, naming the file and the remedy."""
    return CacheError(
        f"Cannot use the repo-map cache at {os.path.join(repo_root, CACHE_FILE_NAME)}: "
        f"{exc}. Delete {CACHE_FILE_NAME} to force a clean rebuild."
    )


def load_cache(repo_root: str) -> sqlite3.Connection:
    """Load or initialize the SQLite cache database for a repository.

    Raises:
        CacheError: The cache file is unreachable, unwritable, not a regular
            file, or not a database repo-map could have written. The message
            names the path and the remedy, so callers report it rather than
            inspecting the underlying `sqlite3` failure.
    """
    cache_file_path = os.path.join(repo_root, CACHE_FILE_NAME)
    connection: sqlite3.Connection | None = None
    try:
        require_regular_file(cache_file_path)
        connection = sqlite3.connect(cache_file_path)
        connection.text_factory = _decode_text
        added_columns = _apply_schema(connection)
    except (sqlite3.Error, OSError) as exc:
        if connection is not None:
            connection.close()
        raise cache_error(repo_root, exc) from exc
    for column in added_columns:
        logger.info("Adding missing cache column '%s'", column)
    return connection


def load_cache_snapshot(repo_root: str) -> sqlite3.Connection:
    """Copy a repository's cache into memory without writing to the repository.

    What a run reads before the user consents to an upload, and all a dry run
    ever reads. The file is opened read-only and copied whole, so a read-only
    target works and the file keeps its exact bytes: an older schema is
    migrated in the copy alone, and nothing written to the copy reaches disk.
    An absent file yields an empty cache, and none is created.

    Raises:
        CacheError: As `load_cache()`, with the same message.
    """
    cache_file_path = os.path.join(repo_root, CACHE_FILE_NAME)
    snapshot = sqlite3.connect(":memory:")
    snapshot.text_factory = _decode_text
    try:
        require_regular_file(cache_file_path)
        if os.path.exists(cache_file_path):
            source = sqlite3.connect(_read_only_uri(cache_file_path), uri=True)
            try:
                source.backup(snapshot)
            finally:
                source.close()
        _apply_schema(snapshot)
    except (sqlite3.Error, OSError) as exc:
        snapshot.close()
        raise cache_error(repo_root, exc) from exc
    return snapshot


def _read_only_uri(cache_file_path: str) -> str:
    """The SQLite URI that reads a cache file without creating anything beside it.

    Even a read-only connection gives a database in WAL mode its ``-wal`` and
    ``-shm`` files, unless the file is declared immutable. repo-map never
    writes that mode, so only a cache from elsewhere is read that way; its own
    keeps the locking that a run in another terminal relies on.
    """
    with open(cache_file_path, "rb") as handle:
        read_version = handle.read(20)[19:]
    uri = f"{Path(cache_file_path).absolute().as_uri()}?mode=ro"
    return f"{uri}&immutable=1" if read_version == b"\x02" else uri


def _decode_text(raw: bytes) -> str:
    """Read a stored string, escaping bytes that are not UTF-8 instead of failing."""
    return raw.decode("utf-8", "backslashreplace")


def relative_cache_key(repo_root: str, file_path: str) -> str:
    """Return a file's cache key: its repository-relative path, forward-slash separated.

    Keying on the relative path is what lets the database travel with the
    repository it describes -- through a rename, a fresh clone, a CI checkout,
    or a container mount at another prefix. Separators are normalized so a
    cache written on Windows still reads on POSIX.

    A row keyed any other way -- an absolute path written before this key
    format -- never matches a key produced here, so it reads as a miss and is
    swept by `prune_cache` at the end of the run. Nothing rewrites such a row
    in place: two absolute keys recorded under different prefixes reduce to the
    same relative key, and updating the second would violate the primary key.

    A name that is not valid UTF-8 reaches Python with lone surrogates, which
    SQLite refuses to store, so those are spelled out as escapes.
    """
    key = os.path.relpath(file_path, repo_root).replace(os.sep, "/")
    return key.encode("utf-8", "backslashreplace").decode("utf-8")


def prune_cache(conn: sqlite3.Connection, scanned_keys: set[str]) -> int:
    """Delete rows outside `scanned_keys`, returning how many were removed.

    Orphans are collected in Python and deleted one key at a time rather than
    with a single ``NOT IN`` clause, which would bind one parameter per scanned
    file and can exceed SQLite's variable limit on a large repository.
    """
    cursor = conn.cursor()
    cursor.execute("SELECT path FROM cache")
    orphaned = [(row[0],) for row in cursor.fetchall() if row[0] not in scanned_keys]
    if orphaned:
        cursor.executemany("DELETE FROM cache WHERE path = ?", orphaned)
        conn.commit()
    return len(orphaned)


def _apply_schema(conn: sqlite3.Connection) -> list[str]:
    """Create the cache table and add any columns a legacy database lacks.

    Returns the columns it added, for the caller to report when the database
    is the repository's own rather than an in-memory copy.

    The repository can ship this file, so its schema is checked before anything
    is read through it: a view or a trigger can run a query that never ends.
    Every cache repo-map has written is one plain table keyed by path.

    A column added to an existing table is `NULL` on every row already there,
    which is what makes the upgrade non-destructive: no row is rewritten, and a
    `NULL` identity column (`model`, `contract_version`) cannot equal a real
    run's value, so a pre-upgrade row reads as a miss and is replaced by the
    next successful analysis.
    """
    cursor = conn.cursor()

    cursor.execute(
        "SELECT count(*) FROM sqlite_master WHERE sql NOT LIKE 'CREATE TABLE %'"
    )
    if cursor.fetchone()[0]:
        raise sqlite3.DatabaseError("it holds something other than a plain table")

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS cache (
            path TEXT PRIMARY KEY,
            hash TEXT,
            description TEXT,
            developer_consideration TEXT,
            imports TEXT,
            functions TEXT,
            maintenance_flag TEXT,
            critical_dependencies TEXT,
            architectural_role TEXT,
            refactoring_suggestions TEXT,
            security_assessment TEXT,
            model TEXT,
            contract_version INTEGER
        )
        """)

    cursor.execute("PRAGMA table_info(cache)")
    existing_columns = {info[1]: info[5] for info in cursor.fetchall()}
    if existing_columns.get("path") != 1 or not (
        {"hash", "description"} <= existing_columns.keys()
    ):
        raise sqlite3.DatabaseError("its table is not one repo-map created")

    new_columns = {
        "developer_consideration": "TEXT",
        "imports": "TEXT",
        "functions": "TEXT",
        "maintenance_flag": "TEXT",
        "critical_dependencies": "TEXT",
        "architectural_role": "TEXT",
        "refactoring_suggestions": "TEXT",
        "security_assessment": "TEXT",
        "model": "TEXT",
        "contract_version": "INTEGER",
    }

    added = [column for column in new_columns if column not in existing_columns]
    for column in added:
        cursor.execute(f"ALTER TABLE cache ADD COLUMN {column} {new_columns[column]}")

    conn.commit()
    return added
