"""
Main script for the repo-map tool.

Provides a CLI for generating a structured summary of a software repository and
enhancing it with AI-generated documentation hints.
"""

import io
import logging
import os
import sys

from repo_map.logging_utils import setup_logging

logger = logging.getLogger(__name__)


def run_main() -> int:
    """Run the application and return the process exit status.

    The status is the one `RepoMapApp.run()` reports, 1 for a configuration
    error or an unexpected exception, or what a shell reports for the matching
    signal: 130 for Ctrl-C, 141 for a closed pipe. The console script exits
    with it.
    """
    setup_logging()
    # Redirected output takes the platform's encoding, which can lack a file
    # name's characters. stderr already escapes those; make stdout match.
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(errors="backslashreplace")

    # Deferred deliberately: importing the application constructs the settings
    # singleton and the shared rate limiter, so an invalid `API_SEMAPHORE_LIMIT`
    # fails here. At module scope that failure lands in the console script's own
    # import statement, where no handler of ours can reach it. `ValueError` is
    # what both `ConfigurationError` and the concurrency guard raise.
    try:
        from repo_map.cli_handler import RepoMapApp
    except ValueError as exc:
        logger.error("%s", exc)
        return 1

    try:
        status = RepoMapApp().run()
        # Flushed here rather than at exit, where a closed pipe can't be caught.
        sys.stdout.flush()
        return status
    except KeyboardInterrupt:
        logger.warning("Process interrupted by user. Exiting.")
        return 130
    except BrokenPipeError:
        # The reader closed the pipe early, as `repo-map --dry-run . | head`
        # does. What is still buffered goes nowhere, so the flush at exit
        # cannot fail on it.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 141
    except Exception:
        logger.error("An unexpected error occurred:", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(run_main())
