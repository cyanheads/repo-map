"""Guards for the names, text, and paths an analyzed repository controls."""

import errno
import os
import stat


def printable(text: str) -> str:
    """Escape every character Python does not call printable, line breaks included.

    A crafted file name or model reply could otherwise add a line to a listing,
    move the terminal's cursor, or carry a lone surrogate, which no UTF-8
    stream can write.
    """
    return "".join(char if char.isprintable() else ascii(char)[1:-1] for char in text)


def require_regular_file(path: str) -> None:
    """Raise `OSError` when ``path`` exists and is not a regular file.

    Called before repo-map opens one of its own files in the analyzed
    repository, which can ship that name as something else. Opening a symbolic
    link would overwrite whatever file it points to, and opening a named pipe
    would wait forever.
    """
    try:
        mode = os.lstat(path).st_mode
    except FileNotFoundError:
        return
    if stat.S_ISLNK(mode):
        raise OSError(errno.ELOOP, "refusing to follow a symbolic link", path)
    if not stat.S_ISREG(mode):
        raise OSError(errno.EINVAL, "not a regular file", path)
