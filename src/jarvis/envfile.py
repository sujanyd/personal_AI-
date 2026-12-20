"""Small, careful edits to a ``.env`` file (used by the HUD's API-key popup)."""

from __future__ import annotations

import os
import re
from pathlib import Path

_NAME = re.compile(r"^[A-Z][A-Z0-9_]*$")


def set_env_value(path: Path, name: str, value: str) -> None:
    """Set ``NAME=value`` in the file, replacing an existing line or appending one.

    Other lines (comments, other settings) are kept as they are. The file is written
    atomically and made readable by the owner only, because it holds secrets.
    """
    if not _NAME.match(name):
        raise ValueError(f"bad variable name {name!r}")
    if any(c in value for c in "\r\n\0") or value != value.strip():
        raise ValueError("value must be a single line without surrounding spaces")
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    pattern = re.compile(rf"^\s*(?:export\s+)?{name}\s*=")
    new_line = f"{name}={value}"
    replaced = False
    out = []
    for line in lines:
        if pattern.match(line):
            if not replaced:
                out.append(new_line)
                replaced = True
            continue  # drop duplicate definitions
        out.append(line)
    if not replaced:
        out.append(new_line)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write("\n".join(out) + "\n")
    os.replace(tmp, path)
    os.chmod(path, 0o600)
