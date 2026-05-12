"""
Command-line entry point.

Usage:
    aesona                                  # interactive TUI
    aesona --key sk_live_...                # set / override the API key
    aesona --base-url https://aesona.ai     # point at a different deploy
    aesona --version                        # print version
"""

from __future__ import annotations

import argparse
import sys

from aesona import __version__


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="aesona",
        description="Interactive CLI for the Aesona persona API.",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="Override the API base URL (also via AESONA_BASE_URL env var).",
    )
    parser.add_argument(
        "--key",
        default=None,
        help="API key for this session (sk_live_…). Persists to ~/.aesona/config.json.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"aesona {__version__}",
    )
    args = parser.parse_args(argv)

    # Lazy import so `aesona --version` and `--help` don't pay the TUI import cost.
    from aesona.tui import run

    run(base_url=args.base_url, key=args.key)


if __name__ == "__main__":
    main(sys.argv[1:])
