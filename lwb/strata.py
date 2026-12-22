"""Managed Strata service: a dedicated transient user unit owns all child processes."""

import array
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import secrets
import socket
import subprocess
import tempfile
import time
import uuid

import requests

from .backend import ServerBackend
from .engines import digest_file, fingerprint, gpu_clear
from .process import ServerLaunchError, ServerStartupTimeout, check_listen_address, process_identity


@dataclass(frozen=True, slots=True)
class StrataProfile:
    engine: str
    config_path: str
    config_sha256: str
    python_path: str
    server_path: str
    server_sha256: str
    binary_sha256: str
    switch_lock: str
    model_alias: str
    context_size: int
    host: str = "127.0.0.1"
    port: int = 18201
    startup_timeout_seconds: float = 600
    structured_output_keywords: tuple[str, ...] = ()

    def __post_init__(self):
        if self.structured_output_keywords:
            raise ValueError("Strata does not provide constrained decoding keywords")
        object.__setattr__(self, "structured_output_keywords", ())
        if self.engine != "strata" or self.host != "127.0.0.1":
            raise ValueError("Strata requires engine=strata and a loopback endpoint")
        for name in ("config_path", "python_path", "server_path", "switch_lock"):
            if not Path(getattr(self, name)).is_absolute():
                raise ValueError(f"{name} must be absolute")
        for name in ("config_sha256", "server_sha256", "binary_sha256"):
            if not re.fullmatch(r"[a-f0-9]{64}", getattr(self, name)):
                raise ValueError(f"{name} must be a pinned SHA256")
        if not self.model_alias or type(self.context_size) is not int or self.context_size < 512:
            raise ValueError("Strata requires a model alias and context size")
        if type(self.port) is not int or not 1 <= self.port <= 65535:
            raise ValueError("invalid Strata port")
        if (
            type(self.startup_timeout_seconds) not in (int, float)
            or not math.isfinite(self.startup_timeout_seconds)
            or not 1 <= self.startup_timeout_seconds <= 1800
        ):
            raise ValueError("invalid Strata startup timeout")

    @property
    def model_path(self):
        return self.config_path

    def validate_artifacts(self):
        for path, expected in (
            (self.config_path, self.config_sha256),
            (self.server_path, self.server_sha256),
        ):
            if digest_file(path) != expected:
                raise ServerLaunchError(f"Strata artifact hash differs: {path}")
        cfg = json.loads(Path(self.config_path).read_text())
        args = cfg.get("args", [])
        if (
            cfg.get("model_name") != self.model_alias
            or args.count("--max-context") != 1
            or int(args[args.index("--max-context") + 1]) != self.context_size
        ):
            raise ServerLaunchError("Strata configured model/context differs from profile")
        if cfg.get("gpu") != [0] or any(
            flag in args for flag in ("--parallel", "--batch", "--split-serve")
        ):
            raise ServerLaunchError("Strata managed profile requires GPU 0 and single concurrency")
        if not Path(cfg["exe"]).is_absolute() or digest_file(cfg["exe"]) != self.binary_sha256:
            raise ServerLaunchError("Strata engine binary hash differs")
        if not os.access(self.python_path, os.X_OK):
            raise ServerLaunchError("Strata Python executable unavailable")
        return cfg


def unit_state(unit):
    if not re.fullmatch(r"lwb-strata-[a-f0-9]{32}\.service", unit):
        raise ServerLaunchError("Invalid managed Strata unit identity")
    result = subprocess.run(
        [
            "systemctl",
            "--user",
            "show",
            unit,
            "-p",
            "LoadState",
            "-p",
            "ActiveState",
            "-p",
            "InvocationID",
            "-p",
            "MainPID",
        ],
        capture_output=True,
        text=True,
        timeout=15,
    )
    state = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)
    if state.get("LoadState") == "not-found":
        return None
    if result.returncode or state.get("LoadState") != "loaded" or not state.get("InvocationID"):
        raise ServerLaunchError("Strata systemd unit identity unavailable")
    return state


def strata_dead(identity):
    return strata_observation(identity) == "stopped"


def strata_observation(identity):
    try:
        state = unit_state(identity["unit"])
        if state is None:
            return "unknown" if identity.get("startup_pending") else "stopped"
        if state["InvocationID"] != identity.get("invocation_id"):
            return "unknown"
        if state["ActiveState"] in {"inactive", "failed"} and state["MainPID"] == "0":
            return "stopped"
        pid = int(state["MainPID"])
        if state["ActiveState"] == "active" and pid > 0 and pid == identity.get("pid"):
            return "running"
        return "unknown"
    except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError, ServerLaunchError):
        return "unknown"


class StrataService:
    def __init__(self):
        self.unit = self.invocation = self.config = self.owner = None
        self.active = 0
        self.secret = None

    def identity(self):
        state = unit_state(self.unit)
        if state is not None and self.invocation and state["InvocationID"] != self.invocation:
            raise ServerLaunchError("Strata service generation changed")
        pid = int(state["MainPID"]) if state else None
        return {
            "kind": "strata",
            "unit": self.unit,
            "invocation_id": self.invocation,
            "startup_pending": self.invocation is None,
            "pid": pid,
            "pid_generation": process_identity(pid),
            "config_fingerprint": fingerprint(self.config),
            "ownership": "workbench_created",
        }

    def status(self):
        if not self.unit:
            return {"pid": None, "running": False, "engine": "strata"}
        identity = self.identity()
        return {
            "pid": identity["pid"],
            "running": bool(identity["pid"]),
            "engine": "strata",
            "instance": identity,
        }

    def is_running_for(self, config):
        return self.config == config and self.unit is not None and self.status()["running"]

    def backend(self, timeout=3600):
        backend = ServerBackend(
            f"http://{self.config.host}:{self.config.port}",
            model_name=self.config.model_alias,
            context_size=self.config.context_size,
            model_path=self.config.config_path,
            timeout_seconds=timeout,
            strict_transport=True,
            label="managed Strata",
        )
        backend._session.headers["Authorization"] = "Bearer " + self.secret
        return backend

    def owns_endpoint(self, pid):
        from .services import owns_listener

        return pid and owns_listener(pid, self.config.host, self.config.port) is True

    def probe(self, backend, identity=None):
        identity = self.identity() if identity is None else identity
        if not self.owns_endpoint(identity["pid"]):
            raise ServerLaunchError("Strata listening socket ownership is unconfirmed")
        response = backend._session.get(
            backend.server_url + "/v1/status", timeout=5, allow_redirects=False,
        )
        response.raise_for_status()
        status = response.json()
        if (
            status.get("service") != "strata"
            or status.get("model") != self.config.model_alias
            or status.get("context", {}).get("native") != self.config.context_size
        ):
            raise ServerLaunchError("Strata runtime identity or context differs from profile")
        return status

    def idle(self):
        backend = self.backend()
        try:
            status = self.probe(backend)
            activity = status.get("activity", {}).get("in_flight")
            if type(activity) is not int or activity != 0:
                raise ServerLaunchError("Strata idle state unconfirmed")
        finally:
            backend._session.close()

    def start(self, config, lease_owner, on_identity=None, **kwargs):
        lazy = kwargs.get("count_only", False)
        if self.unit:
            if self.owner != lease_owner or not self.is_running_for(config):
                raise ServerLaunchError("Strata lease or profile mismatch")
            self.idle()
            backend = self.backend(kwargs.get("timeout_seconds", 3600))
            if not lazy and not self.probe(backend).get("loaded"):
                try:
                    response = backend._session.post(
                        backend.server_url + "/v1/load",
                        json={"model": config.model_alias},
                        timeout=kwargs.get("wait_seconds", config.startup_timeout_seconds),
                        allow_redirects=False,
                    )
                    response.raise_for_status()
                except requests.RequestException as exc:
                    raise ServerStartupTimeout(
                        "Strata reload outcome uncertain; lease retained"
                    ) from exc
                if not self.probe(backend).get("loaded"):
                    raise ServerStartupTimeout("Strata reload not confirmed; lease retained")
            return backend
        cfg = config.validate_artifacts()
        lock_fd = kwargs.get("gate_fd")
        if type(lock_fd) is not int:
            raise ServerLaunchError("Strata requires the shared GPU lock descriptor")
        gpu_clear()
        check_listen_address(config.host, config.port)
        unit = "lwb-strata-" + uuid.uuid4().hex + ".service"
        if unit_state(unit) is not None:
            raise ServerLaunchError("Unexpected managed Strata unit collision")
        self.unit = unit
        self.config, self.owner = config, lease_owner
        self.secret = secrets.token_hex(32)
        if on_identity:
            on_identity(self.identity())
        env = dict(os.environ, STRATA_API_KEY=self.secret)
        command = [
            "systemd-run",
            "--user",
            "--collect",
            "--unit",
            self.unit,
            "--property=Type=exec",
            "--property=KillMode=control-group",
            "--property=TimeoutStopSec=45",
            "--setenv=STRATA_API_KEY=" + self.secret,
            "--working-directory",
            cfg["cwd"],
            config.python_path,
            "-u",
            config.server_path,
            "--engine",
            "strata",
            "--config",
            config.config_path,
            "--host",
            config.host,
            "--port",
            str(config.port),
            "--offline",
            "--no-fit-max-tokens",
        ]
        if lazy:
            command.append("--lazy")
        try:
            with (
                tempfile.TemporaryDirectory(prefix="lwb-strata-") as directory,
                socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener,
            ):
                address = str(Path(directory) / "handoff.sock")
                listener.bind(address)
                listener.listen(1)
                listener.settimeout(20)
                launch_index = command.index(config.python_path)
                command[launch_index:launch_index] = [
                    config.python_path,
                    str(Path(__file__).with_name("strata_launch.py")),
                    address,
                ]
                result = subprocess.run(
                    command, env=env, capture_output=True, text=True, timeout=30
                )
                if result.returncode:
                    detail = result.stderr.replace(self.secret, "[redacted]")[:600]
                    if unit_state(self.unit) is None:
                        self.__init__()
                        raise ServerLaunchError("Strata start failed: " + detail)
                    raise ServerStartupTimeout(
                        "Strata start outcome uncertain: " + detail
                    )
                state = unit_state(self.unit)
                if not state:
                    raise ServerStartupTimeout(
                        "Strata unit disappeared before recording invocation"
                    )
                self.invocation = state["InvocationID"]
                if on_identity:
                    on_identity(self.identity())
                with listener.accept()[0] as connection:
                    descriptors = array.array("i", [lock_fd])
                    connection.sendmsg(
                        [b"L"], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, descriptors)]
                    )
        except (OSError, subprocess.SubprocessError) as exc:
            raise ServerStartupTimeout("Strata launch outcome unknown; GPU lease retained") from exc
        backend = self.backend(kwargs.get("timeout_seconds", 3600))
        deadline = time.monotonic() + kwargs.get("wait_seconds", config.startup_timeout_seconds)
        while time.monotonic() < deadline:
            identity = self.identity()
            if not identity["pid"]:
                raise ServerLaunchError("Strata service exited during startup")
            if not self.owns_endpoint(identity["pid"]):
                time.sleep(0.25)
                continue
            try:
                status = self.probe(backend, identity)
                if status.get("loaded") is True or (lazy and status.get("loaded") is False):
                    return backend
            except (requests.RequestException, ValueError):
                pass
            time.sleep(0.25)
        raise ServerStartupTimeout("Strata readiness timed out; lease retained")

    def begin_request(self, owner):
        if self.owner != owner or self.active or not self.status()["running"]:
            raise ServerLaunchError("Strata execution lease mismatch")
        self.idle()
        self.active = 1

    def end_request(self, owner):
        if self.owner != owner or self.active != 1:
            raise ServerLaunchError("Strata execution lease mismatch")
        self.active = 0

    def acknowledge_dead(self, owner):
        if self.owner != owner or not strata_dead(self.identity()):
            raise ServerLaunchError("Cannot acknowledge live or unknown Strata unit")
        gpu_clear()
        self.__init__()

    def stop(self, lease_owner):
        if self.owner != lease_owner or self.active:
            raise ServerLaunchError("Cannot stop active or foreign Strata service")
        identity = self.identity()
        if not self.invocation:
            raise ServerLaunchError("Strata startup identity unconfirmed")
        if not strata_dead(identity):
            self.idle()
            self.identity()
            result = subprocess.run(
                ["systemctl", "--user", "stop", self.unit],
                capture_output=True,
                text=True,
                timeout=60,
            )
            if result.returncode or not strata_dead(identity):
                raise ServerLaunchError("Strata service stop unconfirmed; lease retained")
        gpu_clear()
        self.__init__()
        return True
