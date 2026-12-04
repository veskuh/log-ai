"""CLI entrypoint placeholder (implemented in Phase 3)."""

from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="log-ai",
        description="Nginx attack detection CLI powered by an INT8 ONNX encoder SLM.",
    )
    parser.add_argument("--version", action="store_true", help="Print version and exit.")
    args = parser.parse_args(argv)
    if args.version:
        from log_ai import __version__

        print(__version__)
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
