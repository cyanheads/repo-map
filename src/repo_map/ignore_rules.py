"""Decides which paths of the analyzed repository its ignore rules exclude.

The rules are matched as Git matches them, without running ``git``. Both the
rules and the paths come from the repository, so every pattern compiles to an
expression that settles each wildcard once: a match takes at most the length of
the path times the length of the pattern, whatever the pattern holds.
"""

import codecs
import logging
import os
import re
import stat
import sys
import unicodedata
from dataclasses import dataclass, replace
from typing import Self

logger = logging.getLogger(__name__)

DEFAULT_IGNORE_PATTERNS = [
    ".git/",
    ".hg/",
    ".svn/",
    "CVS/",
    "__pycache__/",
    "*.pyc",
    "*.pyo",
    "*.pyd",
    ".pytest_cache/",
    ".mypy_cache/",
    ".venv/",
    "venv/",
    "env/",
    "*.env",
    "*.envrc",
    "*.tfvars",
    "*.tfvars.json",
    "*.tfstate",
    "*.tfstate.*",
    "*.ini",
    "*.conf",
    "*.cfg",
    "*secrets.toml",
    "*secrets.yaml",
    "*secrets.yml",
    "*secrets.json",
    "credentials.toml",
    "credentials.json",
    "*.secret.exs",
    "build/",
    "dist/",
    "*.egg-info/",
    "node_modules/",
    ".DS_Store",
    "*.db",
    "*.sqlite3",
    "*.log",
    ".repo-map-cache.db",
    ".repo_map_structure.json",
    "*_repo_map.md",
]

# The members of each `[:name:]` class, as Git defines them: ASCII only.
_NAMED_CLASSES = {
    b"alnum": rb"0-9A-Za-z",
    b"alpha": rb"A-Za-z",
    b"blank": rb"\x20\t",
    b"cntrl": rb"\x00-\x1f\x7f",
    b"digit": rb"0-9",
    b"graph": rb"\x21-\x7e",
    b"lower": rb"a-z",
    b"print": rb"\x20-\x7e",
    b"punct": rb"\x21-\x2f\x3a-\x40\x5b-\x60\x7b-\x7e",
    b"space": rb"\x20\t\n\r",
    b"upper": rb"A-Z",
    b"xdigit": rb"0-9A-Fa-f",
}


@dataclass(frozen=True, slots=True)
class _Rule:
    """One line of a rules file."""

    expression: re.Pattern[bytes]
    """Matches from the start of a path, or of a name when ``by_name``."""
    by_name: bool
    """The pattern has no inner slash, so it applies to a name at any depth."""
    directories_only: bool
    negated: bool

    @classmethod
    def parse(cls, line: bytes, *, fold_case: bool) -> Self | None:
        """Parse one line; None for a blank line or a comment.

        ``fold_case`` makes the rule match in any letter case.

        Raises:
            ValueError: The pattern is malformed. Git keeps such a pattern, but
                nothing ever matches it.
        """
        if line.startswith(b"#"):
            return None
        pattern = _without_trailing_spaces(line)
        negated = pattern.startswith(b"!")
        pattern = pattern[negated:]
        directories_only = pattern.endswith(b"/")
        if directories_only:
            pattern = pattern[:-1]
        if not pattern:
            return None
        return cls(
            expression=_compile(pattern.removeprefix(b"/"), fold_case),
            by_name=b"/" not in pattern,
            directories_only=directories_only,
            negated=negated,
        )


def _without_trailing_spaces(line: bytes) -> bytes:
    """Drop trailing spaces, except one that a backslash escapes."""
    text = line.rstrip(b" ")
    backslashes = len(text) - len(text.rstrip(b"\\"))
    return line[: len(text) + 1] if backslashes % 2 else text


def _compile(pattern: bytes, fold_case: bool) -> re.Pattern[bytes]:
    """Translate a pattern to an expression for `re.Pattern.match()`.

    Git tries every way to divide a name among a pattern's wildcards, which
    takes exponential time. Only the first way matters, though. The text
    between two wildcards has a fixed length, so if any place for it leads to a
    match, the earliest one does too: the wildcard after it can take up the
    rest. Each such stretch, with the wildcard before it, is therefore an
    atomic group, and the last one also has to reach the end.

    ``**`` between slashes stands for any number of directories. By the same
    argument, everything up to the next one is an atomic group of its own.

    ``fold_case`` differs from Git in one detail. A capital letter that is
    escaped or stands alone in brackets folds too, where Git never matches it.

    Raises:
        ValueError: The pattern is malformed.
    """
    # The stretches between single wildcards, in one list per `**/` passed.
    groups = [[bytearray()]]
    open_ended = False
    position = 0
    while position < len(pattern):
        char = pattern[position : position + 1]
        start, position = position, position + 1
        if char == b"*":
            while pattern[position : position + 1] == b"*":
                position += 1
            following = pattern[position : position + 1]
            spans_directories = (
                position - start > 1
                and (start == 0 or pattern[start - 1 : start] == b"/")
                and following in (b"", b"/")
            )
            if not spans_directories:
                groups[-1].append(bytearray())
            elif following:
                position += 1
                groups.append([bytearray()])
            else:
                open_ended = True
        elif char == b"?":
            groups[-1][-1] += b"[^/]"
        elif char == b"[":
            members, position = _bracket_expression(pattern, position)
            groups[-1][-1] += members
        elif char == b"\\":
            if position == len(pattern):
                raise ValueError("nothing follows the last backslash")
            groups[-1][-1] += re.escape(pattern[position : position + 1])
            position += 1
        else:
            groups[-1][-1] += re.escape(char)
    if not open_ended:
        groups[-1][-1] += rb"\Z"

    first, *rest = (
        bytes(head) + b"".join(map(_after_wildcard, stretches))
        for head, *stretches in groups
    )
    expression = first + b"".join(b"(?>(?:[^/]*+/)*?%b)" % group for group in rest)
    return re.compile(expression, re.IGNORECASE if fold_case else 0)


def _after_wildcard(stretch: bytearray) -> bytes:
    """The expression for a single wildcard and the stretch that follows it.

    A stretch that opens with a slash or the end has only one place to go, so
    nothing before it is tried.
    """
    if stretch.startswith((b"/", rb"\Z")):
        return b"[^/]*+%b" % stretch
    return b"(?>[^/]*?%b)" % stretch


def _bracket_expression(pattern: bytes, position: int) -> tuple[bytes, int]:
    """Translate the ``[...]`` whose content starts at ``position``.

    Returns the expression for one character and the position after the closing
    bracket. A range that runs backwards adds only its first character, and no
    bracket expression matches a slash.

    Raises:
        ValueError: The bracket is never closed, or names an unknown class.
    """
    negated = pattern[position : position + 1] in (b"!", b"^")
    position += negated
    first = position
    members = bytearray()
    range_start = b""
    next_bracket = -1
    while (char := pattern[position : position + 1]) != b"]" or position == first:
        if pattern.startswith(b"[:", position):
            # The next "]" ends a class name when a colon precedes it. Otherwise
            # it settles every "[:" before it, and is looked up only once.
            name_start = position + 2
            if next_bracket < name_start:
                next_bracket = pattern.find(b"]", name_start)
            if next_bracket == -1:
                raise ValueError("a bracket is never closed")
            if pattern.endswith(b":", name_start, next_bracket):
                name = pattern[name_start : next_bracket - 1]
                if name not in _NAMED_CLASSES:
                    raise ValueError("unknown character class")
                members += _NAMED_CLASSES[name]
                range_start = b""
                position = next_bracket + 1
                continue

        in_range = (
            char == b"-"
            and range_start
            and pattern[position + 1 : position + 2] not in (b"", b"]")
        )
        if in_range:
            position += 1
            char = pattern[position : position + 1]
        if char == b"\\":
            position += 1
            char = pattern[position : position + 1]
        if not char:
            raise ValueError("a bracket is never closed")
        position += 1

        if not in_range:
            members += re.escape(char)
            range_start = char
            continue
        if range_start <= char:
            members += re.escape(range_start) + b"-" + re.escape(char)
        range_start = b""

    return b"(?!/)[%b%b]" % (b"^" if negated else b"", members), position + 1


def _encoded(path: str) -> bytes:
    """``path`` as Git compares it with a pattern.

    macOS can store an accented letter as two characters. Git joins them there
    before it matches (``core.precomposeunicode``).
    """
    if sys.platform == "darwin":
        path = unicodedata.normalize("NFC", path)
    return os.fsencode(path)


def _folds_case(path: str) -> bool:
    """Whether the file system finds ``path`` with its name in another letter case.

    Git checks the same when it creates a repository (``core.ignorecase``), and
    then ignores ``secrets.json`` for a rule that says ``Secrets.json``.
    """
    directory, name = os.path.split(path)
    try:
        other = os.lstat(os.path.join(directory, name.swapcase()))
        return os.path.samestat(os.lstat(path), other)
    except OSError:
        return False


def _read_rules(path: str) -> list[_Rule]:
    """Parse one rules file: a ``.gitignore`` or a ``.git/info/exclude``.

    Every rules file comes from the analyzed repository, so none can fail the
    scan. A missing file has no rules; a non-regular or unreadable one is
    skipped with a warning. Rules stay bytes, as Git compares them, so a
    pattern matches the name it was written for in any encoding. A leading
    byte-order mark is dropped, as Git drops it, and so is a malformed line,
    with a warning. Git does not read a symlinked ``.gitignore``. Its rules
    still apply here, except the negated ones, so it can only exclude more.
    """
    try:
        if not stat.S_ISREG(os.stat(path).st_mode):
            logger.warning("Skipping ignore rules in %s: not a regular file", path)
            return []
        with open(path, "rb") as handle:
            raw = handle.read()
    except (FileNotFoundError, NotADirectoryError):
        return []
    except OSError as exc:
        logger.warning("Cannot read ignore rules in %s: %s", path, exc)
        return []

    rules: list[_Rule] = []
    fold_case = _folds_case(path)
    is_symlink = os.path.islink(path)
    lines = raw.removeprefix(codecs.BOM_UTF8).split(b"\n")
    for number, line in enumerate(lines, start=1):
        try:
            rule = _Rule.parse(line.removesuffix(b"\r"), fold_case=fold_case)
            if rule and rule.negated and is_symlink:
                raise ValueError("a symlinked rules file cannot re-include anything")
        except ValueError as exc:
            logger.warning(
                "Ignoring pattern %r on line %d of %s: %s",
                os.fsdecode(line),
                number,
                path,
                exc,
            )
            continue
        if rule is not None:
            rules.append(rule)
    return rules


def _directory_rules(
    directory: str, gitignore: list[_Rule] | None = None
) -> list[_Rule]:
    """A directory's ``.git/info/exclude`` rules, then its ``.gitignore`` rules.

    The ``.gitignore`` comes last so it wins a conflict, as Git ranks every
    ``.gitignore`` above ``info/exclude``. ``info/exclude`` exists only where
    ``.git`` is a directory; a ``.git`` file (a linked worktree or submodule)
    is never followed. ``gitignore`` passes rules the caller already read.
    """
    exclude = _read_rules(os.path.join(directory, ".git", "info", "exclude"))
    if gitignore is None:
        gitignore = _read_rules(os.path.join(directory, ".gitignore"))
    return [*exclude, *gitignore]


def _work_tree_top(root_dir: str) -> str:
    """The nearest directory at or above ``root_dir`` that holds a ``.git`` entry.

    Outside a work tree, that is ``root_dir`` itself.
    """
    directory = root_dir
    while not os.path.lexists(os.path.join(directory, ".git")):
        parent = os.path.dirname(directory)
        if parent == directory:
            return root_dir
        directory = parent
    return directory


@dataclass(frozen=True, slots=True)
class _Level:
    """The rules one directory contributes, matched against paths below it."""

    base: bytes
    """The directory, relative to where its paths start, ending in ``/`` unless empty."""
    rules: list[_Rule]

    def verdict(self, path: bytes) -> bool | None:
        """Whether the last rule matching ``path`` excludes it; None when none matches.

        ``path`` starts with ``base`` and ends in ``/`` for a directory. Only
        the path itself is matched, never its parents: the walk does not enter
        an excluded directory, and a negated one re-includes nothing inside it.
        """
        is_directory = path.endswith(b"/")
        path = path[len(self.base) :].removesuffix(b"/")
        name = path.rpartition(b"/")[2]
        for rule in reversed(self.rules):
            if (is_directory or not rule.directories_only) and rule.expression.match(
                name if rule.by_name else path
            ):
                return not rule.negated
        return None


def _excluded_by(levels: tuple[_Level, ...], path: bytes) -> bool:
    """Whether the deepest level with a rule matching ``path`` excludes it."""
    verdicts = (level.verdict(path) for level in reversed(levels))
    return next((verdict for verdict in verdicts if verdict is not None), False)


@dataclass(frozen=True, slots=True)
class IgnoreRules:
    """Decides which paths under the scanned root are excluded.

    A path is excluded when either of two rule sets excludes it, so a rules
    file below the root can narrow eligibility but never widen it:

    - ``root``: ``DEFAULT_IGNORE_PATTERNS``, then the root ``.gitignore``, last
      match winning. Only here can a negation re-include a default exclusion.
      The defaults for files match in any letter case, as language detection
      does, so ``PROD.ENV`` is no way around ``*.env``.
    - ``levels``: Git's own precedence over ``.git/info/exclude`` and every
      ``.gitignore`` from the work-tree top (the nearest directory at or above
      the root holding a ``.git`` entry) down to the path's directory. The
      deepest level with a matching pattern decides.

    The caller asks about each directory before what it holds, and never
    enters an excluded one. The index is never read, so a pattern applies
    whether or not Git tracks the path. Neither is the global excludes file,
    so the outcome depends on the repository alone, and nothing is executed.
    """

    root: _Level
    levels: tuple[_Level, ...]
    prefix: bytes
    """The scanned root relative to the work-tree top, ending in ``/`` unless empty."""
    root_is_ignored: bool
    """The enclosing work tree excludes the scanned root, and so everything in it."""

    @classmethod
    def for_root(cls, root_dir: str) -> Self:
        """The rules at ``root_dir``, seeded with any enclosing work tree's.

        A symlinked ``root_dir`` is resolved first, as Git resolves it: the
        work tree that counts is the one around the directory itself.
        """
        root_dir = os.path.realpath(root_dir)
        gitignore = _read_rules(os.path.join(root_dir, ".gitignore"))
        defaults = [
            rule
            for pattern in DEFAULT_IGNORE_PATTERNS
            if (
                rule := _Rule.parse(
                    pattern.encode(), fold_case=not pattern.endswith("/")
                )
            )
        ]
        top = _work_tree_top(root_dir)
        names = [] if top == root_dir else os.path.relpath(root_dir, top).split(os.sep)

        levels: tuple[_Level, ...] = ()
        prefix = b""
        directory = top
        root_is_ignored = False
        for name in names:
            levels += (_Level(prefix, _directory_rules(directory)),)
            prefix += _encoded(name) + b"/"
            directory = os.path.join(directory, name)
            if _excluded_by(levels, prefix):
                logger.warning(
                    "%s is ignored by the Git rules of the work tree at %s, "
                    "so nothing under it is scanned or sent.",
                    root_dir,
                    top,
                )
                root_is_ignored = True
                break
        levels += (_Level(prefix, _directory_rules(root_dir, gitignore)),)
        return cls(
            root=_Level(b"", [*defaults, *gitignore]),
            levels=levels,
            prefix=prefix,
            root_is_ignored=root_is_ignored,
        )

    def excludes(self, path: str) -> bool:
        """Whether ``path``, root-relative and ending in ``/`` for a directory, is excluded."""
        encoded = _encoded(path)
        return (
            self.root_is_ignored
            or bool(self.root.verdict(encoded))
            or _excluded_by(self.levels, self.prefix + encoded)
        )

    def descend(self, directory: str, path: str) -> Self:
        """The rules inside ``directory``, whose root-relative ``path`` ends in ``/``."""
        rules = _directory_rules(directory)
        if not rules:
            return self
        level = _Level(self.prefix + _encoded(path), rules)
        return replace(self, levels=(*self.levels, level))
