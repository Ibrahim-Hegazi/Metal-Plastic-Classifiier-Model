"""Step 2 - create the project virtual environment and point VS Code at it.

Run with the base Python 3.12 found in step 1 (stdlib only). Idempotent: a healthy venv is
left alone, a missing/broken one is (re)created.
"""
from __future__ import annotations

import json
import subprocess
import sys
import venv
from pathlib import Path

import setup_config as cfg

TAG = "venv"


def venv_is_healthy() -> bool:
    if not cfg.VENV_PYTHON.exists():
        return False
    try:
        result = subprocess.run(
            [str(cfg.VENV_PYTHON), "-c", "import sys, pip; print('.'.join(map(str, sys.version_info[:3])))"],
            capture_output=True, text=True, timeout=120,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    if result.returncode != 0:
        return False
    parts = result.stdout.strip().split(".")
    return len(parts) == 3 and tuple(map(int, parts))[:2] == cfg.REQUIRED_PYTHON[:2]


def create_venv() -> None:
    clear = cfg.VENV_DIR.exists() and any(cfg.VENV_DIR.iterdir())
    if clear and not (cfg.VENV_DIR / "pyvenv.cfg").exists():
        # Never wipe a folder that is not a venv (e.g. a bad MPC_VENV_DIR override).
        sys.exit(f"[{TAG}] {cfg.VENV_DIR} exists, is not empty and is not a virtual environment. "
                 "Remove it or set MPC_VENV_DIR to another location.")
    cfg.log(TAG, f"Creating virtual environment at {cfg.VENV_DIR}")
    cfg.VENV_DIR.parent.mkdir(parents=True, exist_ok=True)
    venv.EnvBuilder(system_site_packages=False, clear=clear, with_pip=True, upgrade_deps=True).create(cfg.VENV_DIR)


def write_vscode_settings() -> None:
    """Make VS Code pick the venv automatically (matters when the venv lives outside the repo)."""
    path = cfg.PROJECT_ROOT / ".vscode" / "settings.json"
    wanted = {
        "python.defaultInterpreterPath": str(cfg.VENV_PYTHON),
        "python.terminal.activateEnvironment": True,
    }
    settings: dict = {}
    if path.exists():
        try:
            settings = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            cfg.log(TAG, f"WARNING: {path} has comments/invalid JSON; not touching it. "
                         f"Select the interpreter manually: {cfg.VENV_PYTHON}")
            return
    if all(settings.get(k) == v for k, v in wanted.items()):
        cfg.log(TAG, "VS Code interpreter setting already up to date.")
        return
    settings.update(wanted)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(settings, indent=4) + "\n", encoding="utf-8")
    cfg.log(TAG, f"Wrote VS Code interpreter setting to {path}")


def main() -> None:
    if sys.version_info[:2] != cfg.REQUIRED_PYTHON[:2]:
        sys.exit(f"[{TAG}] Run this with Python {cfg.REQUIRED_PYTHON[0]}.{cfg.REQUIRED_PYTHON[1]}, "
                 f"not {sys.version.split()[0]}.")
    if venv_is_healthy():
        cfg.log(TAG, f"Virtual environment already healthy at {cfg.VENV_DIR} - skipping creation.")
    else:
        create_venv()
        if not venv_is_healthy():
            sys.exit(f"[{TAG}] Virtual environment was created but is not usable.")
        cfg.log(TAG, "Virtual environment ready.")
    write_vscode_settings()


if __name__ == "__main__":
    main()
