#!/usr/bin/env python3
"""Double-click me to open Jarvis in its own window.

On macOS, double-clicking a .py file runs it with Python Launcher; on Windows, with py.exe.
The first run sets up a private environment in .venv (takes a minute); later runs open
straight away. Close the Jarvis window to stop it.
"""

import os
import shutil
import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
PY = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def has(module: str) -> bool:
    return subprocess.run([str(PY), "-c", f"import {module}"], capture_output=True).returncode == 0


def setup() -> None:
    if sys.version_info < (3, 11):  # noqa: UP036 - the launcher may run on an old system Python
        sys.exit(f"Jarvis needs Python 3.11 or newer; this is {sys.version.split()[0]}.")
    uv = shutil.which("uv")
    if uv and (not PY.exists() or not (has("jarvis") and has("webview"))):
        print("Setting up Jarvis and the app window with uv …")
        subprocess.run([uv, "sync", "--extra", "desktop"], cwd=ROOT, check=True)
        return
    if not PY.exists():
        print("First run: creating a private Python environment in .venv …")
        venv.create(VENV, with_pip=True)
    if not (has("jarvis") and has("webview")):
        print("Installing Jarvis and the app window (one time, about a minute) …")
        subprocess.run(
            [str(PY), "-m", "pip", "install", "-q", "-e", f"{ROOT}[desktop]"], check=True
        )


def main() -> None:
    os.chdir(ROOT)  # .env, data/ and plugins/ live next to this file
    setup()
    print("Opening Jarvis … (close the Jarvis window to quit)")
    sys.exit(subprocess.run([str(PY), "-m", "jarvis.cli", "app"]).returncode)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # keep the launcher window open long enough to read the error
        print(f"\nJarvis couldn't start: {exc}")
        input("Press Enter to close …")
        raise
