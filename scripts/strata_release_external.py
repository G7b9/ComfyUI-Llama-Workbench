#!/usr/bin/python3
"""One-time administrator handoff of the exact, independently launched Strata service."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import select
import signal
import subprocess
from types import SimpleNamespace
from urllib.request import build_opener, ProxyHandler


UNIT = "strata-qwen4-mtp.service"


def instance():
    result = subprocess.run(
        [
            "systemctl",
            "--user",
            "show",
            UNIT,
            "-p",
            "MainPID",
            "-p",
            "InvocationID",
            "-p",
            "ActiveState",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )
    return dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles", required=True, type=Path)
    parser.add_argument("--profile", required=True)
    parser.add_argument(
        "--invocation-id",
        required=True,
        help="Exact systemd InvocationID explicitly authorized for release",
    )
    args = parser.parse_args()
    if not re.fullmatch(r"[a-f0-9]{32}", args.invocation_id):
        parser.error("Expected exact 32-digit systemd invocation ID")
    if not hasattr(os, "pidfd_open") or not hasattr(signal, "pidfd_send_signal"):
        parser.error("Use the system Python with Linux pidfd support (/usr/bin/python3)")
    profile = json.loads(args.profiles.read_text()).get(args.profile, {})
    if profile.get("engine") != "strata":
        parser.error("Expected a configured Strata profile")
    config = SimpleNamespace(**profile)
    for name in ("config", "server"):
        file = Path(getattr(config, name + "_path"))
        if not file.is_absolute() or hashlib.sha256(file.read_bytes()).hexdigest() != getattr(
            config, name + "_sha256"
        ):
            raise RuntimeError(f"External Strata {name} identity mismatch")
    original = instance()
    if (
        original.get("InvocationID") != args.invocation_id
        or original.get("ActiveState") != "active"
    ):
        raise RuntimeError(
            "The authorized external service is no longer active or its generation changed"
        )
    pid = int(original["MainPID"])
    # The pidfd targets this exact process, even if a PID is reused or a new unit
    # invocation appears between the last verification and the signal.
    fd = os.pidfd_open(pid)
    try:
        command = Path(f"/proc/{pid}/cmdline").read_bytes().decode().rstrip("\0").split("\0")
        if config.server_path not in command or config.config_path not in command:
            raise RuntimeError("External service command differs from the authorized profile")
        with build_opener(ProxyHandler({})).open(
            "http://127.0.0.1:50006/v1/status", timeout=5
        ) as response:
            state = json.load(response)
        if (
            state.get("service") != "strata"
            or state.get("model") != config.model_alias
            or state.get("context", {}).get("native") != config.context_size
            or state.get("activity", {}).get("in_flight") != 0
        ):
            raise RuntimeError("External model identity or idle state not confirmed")
        if instance() != original:
            raise RuntimeError("External service generation changed")
        signal.pidfd_send_signal(fd, signal.SIGTERM)
        watcher = select.poll()
        watcher.register(fd, select.POLLIN)
        if not watcher.poll(60000):
            raise RuntimeError("External instance has not exited; leave managed work queued")
    finally:
        os.close(fd)
    print("Authorized external process exited; Workbench will independently verify the GPU handoff")


if __name__ == "__main__":
    main()
