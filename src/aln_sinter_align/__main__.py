"""Module entrypoint allowing `python3 -m aln_sinter_align ...` execution."""

from __future__ import annotations

import sys
from typing import Sequence

from aln_sinter_align.cli import main as cli_main


def dispatch_module_entrypoint(argv: Sequence[str] | None = None) -> int:
    """Invoke the CLI entrypoint with clean error handling and exit code propagation."""
    effective_args = list(argv) if argv is not None else sys.argv[1:]
    if not effective_args:
        effective_args = ["demo"]
    try:
        return cli_main(effective_args)
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        sys.stderr.write(f"aln_sinter_align error: {exc}\n")
        return 1


def _run_as_script() -> None:
    raise SystemExit(dispatch_module_entrypoint())


if __name__ == "__main__":
    _run_as_script()
