"""Scans the repository to identify and summarize files."""

import base64
import hashlib
import logging
import os
import re
import sqlite3
import stat
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from pydantic import TypeAdapter, ValidationError

from repo_map.cache_manager import relative_cache_key
from repo_map.code_parser import outline_source
from repo_map.ignore_rules import IgnoreRules
from repo_map.models import (
    MAX_SOURCE_BYTES,
    SUPPORTED_LANGUAGES,
    SUPPORTED_TEXT_LANGUAGES,
)

logger = logging.getLogger(__name__)

_LANGUAGE_SUFFIXES = tuple(
    sorted(
        (key for key in SUPPORTED_LANGUAGES if key.startswith(".")),
        key=lambda suffix: (-len(suffix), suffix),
    )
)

# A PEM BEGIN line's label. The run is possessive and the closing dashes are a
# lookahead, so each label is read once and those dashes can open the next line.
_PEM_BEGIN_LABEL = re.compile(r"-----BEGIN ([A-Z0-9 ]*+)(?=-----)")
_KEY_LABEL_SUFFIX = re.compile(r"[A-Z ]*")


def _base64_spellings(text: bytes) -> Iterator[str]:
    """The characters base64 always writes for ``text``, for each way it can align.

    Three bytes become four characters, so ``text`` has three spellings,
    depending on how many bytes come before it. The characters at either end
    that also carry a neighbor's bits are left out.
    """
    for lead in range(3):
        encoded = base64.b64encode(bytes(lead) + text).decode("ascii")
        yield encoded[(lead * 8 + 5) // 6 : (lead + len(text)) * 8 // 6]


# The end of a private key's PEM header or footer, in base64. The second label
# is PGP's.
_BASE64_KEY_LABEL = re.compile(
    "|".join(
        re.escape(spelling)
        for label in (b"PRIVATE KEY-----", b"PRIVATE KEY BLOCK-----")
        for spelling in _base64_spellings(label)
    )
)
# What can interrupt a base64 run that is wrapped: white space, escaped line
# breaks, and the quotes, plus signs, and comment markers of a literal split
# over several source lines.
_BASE64_GAP = re.compile(
    r"(?:\\[nrt]|[^A-Za-z0-9+/])"
    r"(?:\\[nrt]|[^A-Za-z0-9+/]|[+/]++(?![A-Za-z0-9]))*+"
)


@dataclass(frozen=True, slots=True)
class SourceSnapshot:
    """A complete eligible source file, the hash of its exact bytes, and their count."""

    source: str
    sha256: str
    size_bytes: int


def _has_private_key_header(source: str) -> bool:
    """Whether ``source`` holds a PEM BEGIN line that labels a private key.

    Matches what ``-----BEGIN [A-Z0-9 ]*PRIVATE KEY[A-Z ]*-----`` matches, in
    linear time: that pattern backtracks quadratically through a long label
    of repeated ``PRIVATE KEY`` runs. Only a label's last run needs checking,
    since every earlier run's suffix contains it.
    """
    for match in _PEM_BEGIN_LABEL.finditer(source):
        _, key, suffix = match[1].rpartition("PRIVATE KEY")
        if key and _KEY_LABEL_SUFFIX.fullmatch(suffix):
            return True
    return False


def _has_encoded_private_key_header(source: str) -> bool:
    """Whether ``source`` holds a private key's PEM header or footer in base64.

    Kubernetes Secrets and kubeconfig files carry keys this way. The label is
    looked for in its encoded form, in the text with every gap closed, so
    neither what comes before the key nor how the run is wrapped can hide it.
    """
    return _BASE64_KEY_LABEL.search(_BASE64_GAP.sub("", source)) is not None


def load_source_snapshot(
    file_path: str,
    language: str | None,
    expected_hash: str | None = None,
) -> SourceSnapshot | None:
    """Load a complete eligible UTF-8 source file without following symlinks.

    Returns ``None`` for anything that must not be uploaded: an unsupported or
    non-text language, a non-regular file, more than ``MAX_SOURCE_BYTES``, a
    NUL byte, invalid UTF-8, a PEM private-key header (plain or in base64), or
    bytes that no longer hash to ``expected_hash``. The key check reads
    content, so no ignore-file negation re-includes such a file, and a document
    that only quotes a key header is skipped too.
    """
    if language not in SUPPORTED_TEXT_LANGUAGES:
        return None

    try:
        file_stat = os.lstat(file_path)
        if not stat.S_ISREG(file_stat.st_mode):
            return None
        with open(file_path, "rb") as handle:
            raw_source = handle.read(MAX_SOURCE_BYTES + 1)
    except OSError as exc:
        logger.warning("Cannot read source file %s: %s", file_path, exc)
        return None

    if len(raw_source) > MAX_SOURCE_BYTES or b"\0" in raw_source:
        return None

    try:
        source = raw_source.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        return None

    if _has_private_key_header(source) or _has_encoded_private_key_header(source):
        logger.warning(
            "Skipping %s: its source contains a private key header", file_path
        )
        return None

    source_hash = hashlib.sha256(raw_source).hexdigest()
    if expected_hash is not None and source_hash != expected_hash:
        logger.warning("Source file changed after scanning; skipping %s", file_path)
        return None

    return SourceSnapshot(source=source, sha256=source_hash, size_bytes=len(raw_source))


def _detect_language(file_path: str) -> str | None:
    """Detect a language by exact basename, then longest matching suffix."""
    basename = os.path.basename(file_path).lower()
    if language := SUPPORTED_LANGUAGES.get(basename):
        return language

    for suffix in _LANGUAGE_SUFFIXES:
        if basename.endswith(suffix):
            return SUPPORTED_LANGUAGES[suffix]
    return None


_STRING_MAP = TypeAdapter(dict[str, str])


def _cached_analysis(row: tuple[Any, ...]) -> dict[str, Any] | None:
    """A cache row's analysis, or None when it is not what repo-map writes.

    The repository can ship its own cache, so a row is as untrusted as the
    source: a value of the wrong type would only fail later, while a request
    is built or the report is written.
    """
    if not all(value is None or isinstance(value, str) for value in row):
        return None
    try:
        _STRING_MAP.validate_json(row[4] or "{}")
    except ValidationError:
        return None
    return {
        "description": row[1] or "",
        "developer_consideration": row[2] or "",
        "maintenance_flag": row[3] or "Unknown",
        "critical_dependencies": row[4] or "{}",
        "architectural_role": row[5] or "Unknown",
        "refactoring_suggestions": row[6] or "None",
        "security_assessment": row[7] or "None",
    }


def _process_file(
    full_path: str, rel_path: str, level: int, cache_conn: sqlite3.Connection
) -> dict[str, Any]:
    """Return a single file's metadata: its outline, and any cached analysis.

    The two path fields are not interchangeable: ``path`` is absolute and is
    what every disk read resolves (the process working directory is not
    necessarily the repository root), while ``rel_path`` is the portable cache
    key and is the only value the cache is ever queried or written with.

    This lookup matches on the hash alone and ignores the row's ``model`` and
    ``contract_version``. Whether a stored analysis is still valid is
    ``cli_handler.plan_upload()``'s call, and any field hydrated here
    from a row that fails it is overwritten by the analysis that follows.
    """
    language = _detect_language(full_path)

    file_info: dict[str, Any] = {
        "name": os.path.basename(full_path),
        "path": full_path,
        "rel_path": rel_path,
        "level": level,
        "type": "file",
        "language": language,
        "source_eligible": False,
    }

    if not language:
        return file_info

    snapshot = load_source_snapshot(full_path, language)
    if snapshot is None:
        return file_info

    outline = outline_source(snapshot.source, language, full_path)
    file_info.update(
        {
            "source_eligible": True,
            "size_bytes": snapshot.size_bytes,
            "classes": outline.classes,
            "functions": outline.functions,
            "constants": outline.constants,
            "imports": outline.imports,
            "description": outline.docstring,
            "hash": snapshot.sha256,
        }
    )
    cursor = cache_conn.cursor()
    cursor.execute(
        """
        SELECT hash,
               description,
               developer_consideration,
               maintenance_flag,
               critical_dependencies,
               architectural_role,
               refactoring_suggestions,
               security_assessment
        FROM cache
        WHERE path = ?
        """,
        (rel_path,),
    )
    row = cursor.fetchone()

    if row and row[0] == snapshot.sha256 and (analysis := _cached_analysis(row)):
        file_info.update(analysis)
    return file_info


def summarize_repo(
    root_dir: str, cache_conn: sqlite3.Connection
) -> list[dict[str, Any]]:
    """Summarize the repository, each directory followed by everything below it.

    Directory candidates are matched with a trailing separator so directory-only
    ignore patterns (``build/``) apply to them, pruning the walk instead of
    emitting an empty node and discarding the subtree one file at a time. A
    pruned directory is never read, its rules files included; each directory
    that is entered adds its own rules (``IgnoreRules``) for the entries below.

    The walk keeps its own stack, so the depth of the tree is not bounded by
    Python's recursion limit.
    """
    summary: list[dict[str, Any]] = []
    abs_root_dir = os.path.abspath(root_dir)

    def entries_in(directory: str) -> Iterator[os.DirEntry[str]]:
        try:
            with os.scandir(directory) as listing:
                entries = [entry for entry in listing if not entry.is_symlink()]
        except OSError as exc:
            logger.warning("Cannot read directory %s: %s", directory, exc)
            return iter(())
        entries.sort(
            key=lambda entry: (
                not entry.is_dir(follow_symlinks=False),
                entry.name,
            )
        )
        return iter(entries)

    # One frame per open directory: the entries left in it, its root-relative
    # path, and the rules that apply inside it.
    stack = [(entries_in(abs_root_dir), "", IgnoreRules.for_root(abs_root_dir))]
    while stack:
        entries, relative_dir, rules = stack[-1]
        entry = next(entries, None)
        if entry is None:
            stack.pop()
            continue

        level = len(stack) - 1
        full_path = entry.path
        is_directory = entry.is_dir(follow_symlinks=False)
        relative_path = f"{relative_dir}{entry.name}"
        candidate = f"{relative_path}/" if is_directory else relative_path
        if rules.excludes(candidate):
            continue

        if is_directory:
            summary.append(
                {
                    "name": entry.name,
                    "path": full_path,
                    "level": level,
                    "type": "directory",
                }
            )
            inner_rules = rules.descend(full_path, candidate)
            stack.append((entries_in(full_path), candidate, inner_rules))
        elif entry.is_file(follow_symlinks=False):
            summary.append(
                _process_file(
                    full_path,
                    relative_cache_key(abs_root_dir, full_path),
                    level,
                    cache_conn,
                )
            )

    return summary
