"""Tests for the logging handler."""

import logging

from repo_map.logging_utils import setup_logging

logger = logging.getLogger("repo_map.test")


def test_a_record_is_one_escaped_line_on_stderr(capsys) -> None:
    """A line break in a file name must not start what reads as another record."""
    setup_logging()

    logger.warning(
        "Skipping %s", "a\x1b[2K\n2026-01-01 00:00:00,000 - INFO - forged.py"
    )

    captured = capsys.readouterr()
    assert captured.out == ""
    (line,) = captured.err.splitlines()
    assert line.endswith(
        " - WARNING - Skipping a\\x1b[2K\\n2026-01-01 00:00:00,000 - INFO - forged.py"
    )


def test_a_traceback_keeps_its_lines_and_is_escaped(capsys) -> None:
    setup_logging()

    try:
        raise ValueError("bad \x1b[2K")
    except ValueError:
        logger.error("Failed:", exc_info=True)

    first, second, *_, last = capsys.readouterr().err.splitlines()
    assert first.endswith(" - ERROR - Failed:")
    assert second == "Traceback (most recent call last):"
    assert last == "ValueError: bad \\x1b[2K"
