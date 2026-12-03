# HANDOVER-NOTE: Checkpoint and resume support: serialize solver state and handle interruptions, signals, and continuation.
# Reading entry points: StopController, add_checkpoint_arguments, default_checkpoint_path, resolve_resume_path, save_checkpoint.
# I/O and run instructions: the matching file page under QHD_project_website/pages/code/.
"""Crash-safe checkpoint helpers for long-running OPF experiments."""

from __future__ import annotations

import argparse
import os
import pickle
import signal
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any


CHECKPOINT_VERSION = 1
RESTART_EXIT_CODE = 75


class StopController:
    """Record scheduler stop signals without interrupting solver internals."""

    def __init__(self) -> None:
        self.requested = False
        self.signal_number: int | None = None

    def request_stop(self, signum: int, _frame: Any) -> None:
        self.requested = True
        self.signal_number = signum

    def install(self) -> None:
        for signal_name in ("SIGUSR1", "SIGTERM"):
            signum = getattr(signal, signal_name, None)
            if signum is not None:
                signal.signal(signum, self.request_stop)


def add_checkpoint_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Checkpoint destination (default: checkpoints/<N>bus/latest.pkl).",
    )
    parser.add_argument(
        "--resume",
        default="auto",
        help="'auto', 'never', or an explicit checkpoint path (default: auto).",
    )
    parser.add_argument(
        "--max-runtime-hours",
        type=float,
        default=None,
        help="Override the safe Python runtime limit in hours.",
    )


def default_checkpoint_path(n_bus: int, variant: str = "standard") -> Path:
    return Path("checkpoints") / f"{n_bus}bus-{variant}" / "latest.pkl"


def resolve_resume_path(resume: str, checkpoint_path: Path) -> Path | None:
    normalized = resume.strip().lower()
    if normalized == "never":
        return None
    if normalized == "auto":
        return checkpoint_path if checkpoint_path.exists() else None
    path = Path(resume)
    if not path.exists():
        raise FileNotFoundError(f"Resume checkpoint does not exist: {path}")
    return path


def save_checkpoint(
    path: Path,
    state: dict[str, Any],
    *,
    n_bus: int,
    mode: str,
    config: Any,
) -> None:
    """Atomically replace *path*, preserving the previous valid checkpoint."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "checkpoint_version": CHECKPOINT_VERSION,
        "n_bus": int(n_bus),
        "mode": mode,
        "config": asdict(config),
        "state": state,
    }
    temp_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", prefix=f".{path.name}.", suffix=".tmp", dir=path.parent,
            delete=False,
        ) as stream:
            temp_name = stream.name
            pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    finally:
        if temp_name is not None and os.path.exists(temp_name):
            os.unlink(temp_name)


def load_checkpoint(path: Path, *, n_bus: int, mode: str) -> dict[str, Any]:
    """Load and validate a checkpoint created by :func:`save_checkpoint`."""
    path = Path(path)
    with path.open("rb") as stream:
        payload = pickle.load(stream)
    if payload.get("checkpoint_version") != CHECKPOINT_VERSION:
        raise ValueError(f"Unsupported checkpoint version in {path}")
    if payload.get("n_bus") != int(n_bus):
        raise ValueError(
            f"Checkpoint bus mismatch: expected {n_bus}, got {payload.get('n_bus')}"
        )
    if payload.get("mode") != mode:
        raise ValueError(
            f"Checkpoint mode mismatch: expected {mode}, got {payload.get('mode')}"
        )
    state = payload.get("state")
    if not isinstance(state, dict):
        raise ValueError(f"Checkpoint state is invalid: {path}")
    return state
