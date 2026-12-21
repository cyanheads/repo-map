"""Tests for the guards on names, text, and paths an analyzed repository controls."""

import errno
import os

import pytest

from repo_map.untrusted import printable, require_regular_file


@pytest.mark.parametrize(
    ("text", "escaped"),
    [
        ("src/naïve 日本.py", "src/naïve 日本.py"),
        ("a\n999\tb.py", "a\\n999\\tb.py"),
        ("a\x1b[2K.py", "a\\x1b[2K.py"),
        ("caf\udce9.py", "caf\\udce9.py"),
        ("a\u202egpj.py", "a\\u202egpj.py"),
    ],
)
def test_printable_escapes_only_what_could_move_the_cursor_or_break_the_line(
    text: str, escaped: str
) -> None:
    assert printable(text) == escaped


def test_a_link_is_not_a_regular_file_even_when_its_target_is_missing(
    tmp_path,
) -> None:
    link = tmp_path / "link"
    link.symlink_to(tmp_path / "absent")

    with pytest.raises(OSError) as raised:
        require_regular_file(str(link))

    assert raised.value.errno == errno.ELOOP
    assert raised.value.filename == str(link)


def test_a_named_pipe_and_a_directory_are_refused(tmp_path) -> None:
    pipe = tmp_path / "pipe"
    os.mkfifo(pipe)

    for path in (pipe, tmp_path):
        with pytest.raises(OSError, match="not a regular file"):
            require_regular_file(str(path))


def test_a_regular_file_and_a_missing_one_are_accepted(tmp_path) -> None:
    regular = tmp_path / "regular"
    regular.write_text("", encoding="utf-8")

    require_regular_file(str(regular))
    require_regular_file(str(tmp_path / "absent"))
