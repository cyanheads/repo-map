"""Tests for the Git ignore rules, each expectation checked against Git itself."""

import os
import shutil
import subprocess
import sys
import unicodedata
from pathlib import Path

import pytest

from repo_map import ignore_rules
from repo_map.ignore_rules import IgnoreRules

#: A pattern, then the paths it ignores and paths it does not. A path ending in
#: "/" is a directory. Bytes stand for names that are not UTF-8.
PATTERNS = [
    # Names, and patterns anchored by a slash.
    (b"key.json", ["key.json", "a/b/key.json"], ["key.jsonx", "xkey.json"]),
    (b"/key.json", ["key.json"], ["a/key.json"]),
    (b"a/key.json", ["a/key.json"], ["b/a/key.json", "key.json"]),
    (b"out/", ["out/", "a/out/"], ["out"]),
    (b"a/out/", ["a/out/"], ["out/", "b/a/out/"]),
    # Single wildcards stop at a slash.
    (b"*.key", ["a.key", ".key", "d/a.key"], ["a.keys"]),
    (b"a*b*c", ["abc", "axbxc", "abbcc"], ["acb", "abcd"]),
    (b"*ab", ["ab", "aab", "abab"], ["aba"]),
    (b"/a*/x", ["a/x", "ab/x"], ["a/b/x", "x"]),
    (b"/*/x", ["a/x"], ["x", "a/b/x"]),
    (b"?.md", ["a.md"], [".md", "ab.md"]),
    (b"a?b", ["a-b", "a\nb"], ["ab"]),
    # "**" spans directories only between slashes.
    (b"**/x", ["x", "a/x", "a/b/x"], ["ax"]),
    (b"a/**/x", ["a/x", "a/b/x", "a/b/c/x"], ["x", "b/a/x"]),
    (b"a/**/b/**/x", ["a/b/x", "a/c/b/b/x"], ["a/c/x"]),
    (b"a/**", ["a/x", "a/b/"], ["a/", "b/a/"]),
    # Git before 2.52 also matches "a/b/x" here.
    (b"a**/x", ["a/x", "ab/x"], ["b/x"]),
    (b"a/**x", ["a/x", "a/bx"], ["a/b/x"]),
    # Bracket expressions.
    (b"dump[0-9].sql", ["dump1.sql"], ["dumpx.sql", "dump10.sql"]),
    (b"dump[[:digit:]].sql", ["dump1.sql"], ["dumpx.sql", "dumpd.sql"]),
    (b"x[[:upper:][:punct:]z]", ["xA", "x-", "xz"], ["xa", "x1"]),
    (b"x[!a-c]", ["xd", "x-"], ["xa", "x"]),
    (b"x[^a-c]", ["xd"], ["xb"]),
    (b"x[]a]", ["x]", "xa"], ["xb"]),
    (b"x[!]a]", ["xb"], ["x]", "xa"]),
    (b"x[\\]]y", ["x]y"], ["xy", "x\\y"]),
    (b"x[a-]", ["xa", "x-"], ["xb"]),
    (b"x[c-a]", ["xc"], ["xa", "xb"]),
    (b"x[[:]", ["x[", "x:"], ["xa"]),
    (b"a[/x]b", ["axb"], ["a/b"]),
    # Escapes, spaces, and markers.
    (b"\\*.md", ["*.md"], ["a.md"]),
    (b"\\#a", ["#a"], ["a"]),
    (b"\\!a", ["!a"], ["a"]),
    (b"# a", [], ["# a", "a"]),
    (b"a.md   ", ["a.md"], ["a.md   "]),
    (b"a\\ ", ["a "], ["a"]),
    (b"a.md\r", ["a.md"], []),
    # Names are bytes.
    ("caf\u00e9".encode(), ["caf\u00e9"], ["cafe"]),
    ("a\u2028b".encode(), ["a\u2028b"], ["a", "b"]),
    # Malformed patterns match nothing.
    (b"a[bc", [], ["a[bc", "ab"]),
    (b"a\\", [], ["a", "a\\"]),
    (b"a[[:nope:]]", [], ["an", "a["]),
]
#: The same, where the file system does not tell letter case apart.
FOLDED_PATTERNS = [
    (b"Secrets.json", ["secrets.json", "a/SECRETS.JSON"], ["secret.json"]),
    (b"Private/", ["private/"], ["private"]),
    (b"a/*.PEM.txt", ["A/k.pem.TXT"], ["k.pem.txt"]),
    (b"x[B-C]", ["xb", "XC"], ["xa"]),
    (b"x[!b-c]", ["xA"], ["xB"]),
    (b"x[[:upper:]]", ["xa"], ["x1"]),
    # Only ASCII letters have two cases.
    ("\u00c9.md".encode(), ["\u00c9.MD"], ["\u00e9.md"]),
]
CASES = [
    pytest.param(fold_case, pattern, path, ignored, id=f"{pattern!r}-{path!r}")
    for fold_case, table in ((False, PATTERNS), (True, FOLDED_PATTERNS))
    for pattern, matching, others in table
    for ignored, paths in ((True, matching), (False, others))
    for path in paths
]


def _write(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


@pytest.mark.parametrize(("fold_case", "pattern", "path", "ignored"), CASES)
def test_a_pattern_ignores_what_git_says_it_ignores(
    tmp_path, monkeypatch, fold_case, pattern, path, ignored
) -> None:
    monkeypatch.setattr(ignore_rules, "_folds_case", lambda _: fold_case)
    _write(tmp_path / ".gitignore", pattern + b"\n")

    assert IgnoreRules.for_root(str(tmp_path)).excludes(path) is ignored


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
@pytest.mark.parametrize(
    ("ignorecase", "table"), [("false", PATTERNS), ("true", FOLDED_PATTERNS)]
)
def test_git_agrees_with_every_expected_result(tmp_path, ignorecase, table) -> None:
    """Keeps the table honest: `git check-ignore` decides each case on its own."""
    environment = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull}
    wrong = []
    for number, (pattern, matching, others) in enumerate(table):
        root = tmp_path / str(number)
        root.mkdir()
        for arguments in (["init", "-q"], ["config", "core.ignorecase", ignorecase]):
            subprocess.run(["git", *arguments], cwd=root, env=environment, check=True)
        _write(root / ".gitignore", pattern + b"\n")
        for path in [*matching, *others]:
            # A trailing slash is all that tells git a missing path is a directory.
            target = root / path
            if path.endswith("/"):
                target.mkdir(parents=True)
            elif not target.exists():
                _write(target, b"")
            status = subprocess.run(
                ["git", "check-ignore", "-q", "--no-index", "--", path.rstrip("/")],
                cwd=root,
                env=environment,
            ).returncode
            if (status == 0) is not (path in matching):
                wrong.append((pattern, path))
            shutil.rmtree(root / Path(path).parts[0], ignore_errors=True)
            target.unlink(missing_ok=True)

    assert wrong == []


def test_letter_case_counts_only_where_the_file_system_tells_it_apart(tmp_path) -> None:
    _write(tmp_path / ".gitignore", b"Secrets.json\n")
    folds_case = (tmp_path / ".GITIGNORE").exists()

    assert IgnoreRules.for_root(str(tmp_path)).excludes("secrets.json") is folds_case


def test_a_decomposed_name_on_macos_matches_a_composed_pattern(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(sys, "platform", "darwin")
    _write(tmp_path / ".gitignore", "/caf\u00e9/key.json\n".encode())
    path = unicodedata.normalize("NFD", "caf\u00e9/key.json")

    assert IgnoreRules.for_root(str(tmp_path)).excludes(path)


def test_a_symlinked_target_keeps_the_rules_of_the_work_tree_it_is_in(tmp_path) -> None:
    (tmp_path / "outer" / ".git").mkdir(parents=True)
    _write(tmp_path / "outer" / ".gitignore", b"secret.json\n")
    (tmp_path / "outer" / "lib").mkdir()
    (tmp_path / "alias").symlink_to(tmp_path / "outer" / "lib")

    assert IgnoreRules.for_root(str(tmp_path / "alias")).excludes("secret.json")


def test_a_symlinked_gitignore_excludes_but_never_re_includes(tmp_path, caplog) -> None:
    """Git does not read one, so what it negates stays ignored."""
    _write(tmp_path / ".gitignore", b"secret.json\n")
    _write(tmp_path / "rules", b"!secret.json\nextra.json\n")
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / ".gitignore").symlink_to(tmp_path / "rules")

    rules = IgnoreRules.for_root(str(tmp_path)).descend(str(tmp_path / "a"), "a/")

    assert rules.excludes("a/secret.json")
    assert rules.excludes("a/extra.json")
    assert "cannot re-include anything" in caplog.text


def test_the_last_matching_line_decides(tmp_path) -> None:
    _write(tmp_path / ".gitignore", b"*.json\n!keep.json\n/a/keep.json\n")
    rules = IgnoreRules.for_root(str(tmp_path))

    assert [
        rules.excludes(path) for path in ("x.json", "keep.json", "a/keep.json")
    ] == [
        True,
        False,
        True,
    ]


def test_a_negated_directory_does_not_re_include_what_it_holds(tmp_path) -> None:
    """`!c/` keeps the directory; the rule above it still ignores the file inside."""
    _write(tmp_path / "a" / ".gitignore", b"*.sql\n")
    _write(tmp_path / "a" / "b" / ".gitignore", b"!c/\n")
    (tmp_path / "a" / "b" / "c").mkdir()
    rules = IgnoreRules.for_root(str(tmp_path))
    for path in ("a/", "a/b/", "a/b/c/"):
        assert not rules.excludes(path)
        rules = rules.descend(str(tmp_path / path), path)

    assert rules.excludes("a/b/c/dump.sql")
    assert not rules.excludes("a/b/c/readme.md")


def test_an_ignored_ancestor_of_the_target_ignores_everything_in_it(tmp_path) -> None:
    """A rules file inside an ignored directory is never read, so it cannot help."""
    (tmp_path / ".git").mkdir()
    _write(tmp_path / ".gitignore", b"vendor/\n")
    _write(tmp_path / "vendor" / ".gitignore", b"!lib/\n!*\n")
    target = tmp_path / "vendor" / "lib"
    target.mkdir()

    assert IgnoreRules.for_root(str(target)).excludes("app.py")


@pytest.mark.parametrize("name", [b"\xff.json", b"a\xffb/x.json"])
def test_a_name_that_is_not_utf_8_is_matched_by_its_bytes(tmp_path, name) -> None:
    _write(tmp_path / ".gitignore", b"/" + name.replace(b"a", b"[a]") + b"\n")

    assert IgnoreRules.for_root(str(tmp_path)).excludes(os.fsdecode(name))


SLOW_PATTERNS = """
import sys
from pathlib import Path
from repo_map.ignore_rules import IgnoreRules

name, deep = "a" * 200, "a/" * 2_000 + "a"
patterns = [
    "*a" * 60 + "b",                 # every way to split a name among wildcards
    "*[!b]?" * 40 + "b",
    "**/a/" * 300 + "b",             # every way to split a path among "**/"
    "**/*a*a/" * 100 + "b",
    "**/" + "*/" * 1_000 + "b",
    "x[" + "[:" * 100_000 + "a]b",    # a class name that never ends
]
Path(sys.argv[1], ".gitignore").write_text("\\n".join(patterns) + "\\nlast.json\\n")
rules = IgnoreRules.for_root(sys.argv[1])
print(rules.excludes(name), rules.excludes(deep), rules.excludes("last.json"))
"""


def test_no_pattern_can_stall_the_scan(tmp_path) -> None:
    """The child process bounds a regression, which would run for hours -- issue #42."""
    result = subprocess.run(
        [sys.executable, "-c", SLOW_PATTERNS, str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout == "False False True\n"
