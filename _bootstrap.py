from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Optional


def _in_virtualenv() -> bool:
    """Return True when the current interpreter already comes from a venv."""
    return (
        hasattr(sys, "base_prefix")
        and sys.prefix != getattr(sys, "base_prefix", sys.prefix)
        or Path(sys.executable).as_posix().lower().find("/.venv/") != -1
        or Path(sys.executable).as_posix().lower().find("\\.venv\\") != -1
    )


def ensure_venv(*, script_file: Optional[str] = None, module_name: Optional[str] = None) -> None:
    """Re-exec the current entrypoint with the repo .venv if the current interpreter is global."""
    if _in_virtualenv():
        return

    root = Path(__file__).resolve().parent
    venv_python = root / ".venv" / "Scripts" / "python.exe"
    if not venv_python.exists():
        return

    args = [str(venv_python)]
    if module_name:
        args.extend(["-m", module_name])
    elif script_file:
        args.append(str(Path(script_file).resolve()))
    else:
        return

    args.extend(sys.argv[1:])
    os.execv(str(venv_python), args)
