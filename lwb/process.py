"""Safely own a single external llama-server process for this node package."""

from __future__ import annotations

import hashlib
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit
import uuid

import requests

from .backend import ServerBackend, normalize_server_url


class ServerLaunchError(RuntimeError):
    """The configured local llama-server could not be started."""


class ServerStartupTimeout(ServerLaunchError):
    """Readiness deadline expired; the child may still be loading the model."""


def check_listen_address(host: str, port: int) -> None:
    """Ask the OS whether the configured addresses can bind this TCP port."""
    host = host.strip().strip("[]")
    try:
        addresses = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        for family, kind, protocol, _, address in addresses:
            with socket.socket(family, kind, protocol) as probe:
                if os.name == "nt":
                    probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
                else:
                    probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                probe.bind(address)
    except OSError as exc:
        raise ServerLaunchError(
            "Configured listen address is unavailable or occupied by a process "
            "not owned by this Workbench session"
        ) from exc


def process_identity(pid: int) -> dict | None:
    """Read a Linux process generation while it can still be identified."""
    if type(pid) is not int or pid <= 0:
        return None
    try:
        boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except (OSError, IndexError):
        return None
    if not boot or len(stat) < 20 or stat[0] in {"Z", "X"}:
        return None
    return {"pid": pid, "start_ticks": stat[19], "boot_id": boot}


def process_observation(identity: dict) -> str:
    """Observe the recorded generation without a lock, network call or command."""
    pid = identity.get("pid")
    if type(pid) is not int or pid <= 0 or not identity.get("start_ticks"):
        return "unknown"
    try:
        boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        return "unknown"
    if not boot or identity.get("boot_id") in {None, "", "unknown"}:
        return "unknown"
    if identity["boot_id"] != boot:
        return "stopped"
    try:
        stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except FileNotFoundError:
        return "stopped"
    except (OSError, IndexError):
        return "unknown"
    if len(stat) < 20:
        return "unknown"
    if stat[0] in {"Z", "X"} or stat[19] != identity["start_ticks"]:
        return "stopped"
    return "running"


@dataclass(frozen=True, slots=True)
class ServerLaunchConfig:
    binary_path: str
    model_path: str
    host: str = "127.0.0.1"
    port: int = 8080
    context_size: int = 8192
    gpu_layers: int = -1
    mmproj_path: str = ""
    extra_args: str = ""

    def __post_init__(self) -> None:
        if not str(self.model_path).strip():
            raise ValueError("model_path is required")
        if str(self.model_path).endswith(".ninfer"):
            raise ValueError(".ninfer weights require a managed NInfer profile")
        if not 1 <= int(self.port) <= 65535:
            raise ValueError("port must be between 1 and 65535")
        if int(self.context_size) < 512:
            raise ValueError("context_size must be at least 512")
        if not str(self.host).strip():
            raise ValueError("host is required")

    def fingerprint(self, resolved_binary: str) -> str:
        fields = "\0".join(
            [
                str(Path(resolved_binary).resolve()),
                str(Path(self.model_path).resolve()),
                self.host,
                str(self.port),
                str(self.context_size),
                str(self.gpu_layers),
                str(Path(self.mmproj_path).resolve()) if self.mmproj_path else "",
                self.extra_args,
            ]
        )
        return hashlib.sha256(fields.encode("utf-8")).hexdigest()


def _resolve_binary(value: str) -> str:
    requested = str(value or "").strip() or os.environ.get("LWB_LLAMA_SERVER_BINARY", "").strip()
    if requested:
        path = Path(requested).expanduser()
        if not path.is_file():
            raise ServerLaunchError(f"llama-server binary was not found: {path}")
        return str(path.resolve())
    for name in ("llama-server", "llama-server.exe"):
        found = shutil.which(name)
        if found:
            return found
    raise ServerLaunchError(
        "Cannot find llama-server. Set binary_path, LWB_LLAMA_SERVER_BINARY, or add llama-server to PATH."
    )


def _parse_extra_args(value: str) -> list[str]:
    try:
        # Widgets use the same double-quote syntax on every platform.  The
        # non-POSIX shlex mode keeps the quote characters, which would turn a
        # quoted Windows value into a different argv item.
        return shlex.split(str(value or ""), posix=True)
    except ValueError as exc:
        raise ServerLaunchError(f"Invalid extra_args quoting: {exc}") from exc


class OwnedServer:
    """One positively-owned server process, never discovered or killed by name."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._log_lock = threading.Lock()
        self._lease_owner = "legacy"
        self._active_requests = 0
        self._session = requests.Session()
        self._session.trust_env = False
        self._process: subprocess.Popen[str] | None = None
        self._instance_token: str | None = None
        self._pidfd: int | None = None
        self._config_fingerprint = ""
        self._config: ServerLaunchConfig | None = None
        self._binary = ""
        self._command: list[str] = []
        self._started_at: float | None = None
        self._logs: list[str] = []
        self._capture_startup_logs = True
        self._log_thread: threading.Thread | None = None

    @property
    def is_running(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def is_running_for(self, config: ServerLaunchConfig) -> bool:
        """Return whether this exact launch configuration is already live."""

        with self._lock:
            return self.is_running and self._config == config

    @staticmethod
    def _redact(line: str) -> str:
        import re
        if re.search(r"prompt|authorization|api[_-]?key|bearer", line, re.I):
            return "[private diagnostic line omitted]"
        return line

    def _record_logs(self, process: subprocess.Popen[str]) -> None:
        if process.stdout is None:
            return
        for line in iter(process.stdout.readline, ""):
            with self._log_lock:
                if not self._capture_startup_logs:
                    continue
                self._logs.append(self._redact(line.rstrip()))
                if len(self._logs) > 200:
                    del self._logs[:-200]

    def _command_for(self, binary: str, config: ServerLaunchConfig) -> list[str]:
        model = Path(config.model_path).expanduser()
        if not model.is_file():
            raise ServerLaunchError(f"model_path was not found: {model}")
        args = [
            binary,
            "-m",
            str(model.resolve()),
            "--host",
            config.host.strip(),
            "--port",
            str(config.port),
            "-c",
            str(config.context_size),
            "-ngl",
            str(config.gpu_layers),
        ]
        if config.mmproj_path.strip():
            projector = Path(config.mmproj_path).expanduser()
            if not projector.is_file():
                raise ServerLaunchError(f"mmproj_path was not found: {projector}")
            args.extend(["--mmproj", str(projector.resolve())])
        args.extend(_parse_extra_args(config.extra_args))
        return args

    @staticmethod
    def _probe(binary: str) -> None:
        """Give forked binaries an early, readable failure without imposing a version pin."""
        try:
            completed = subprocess.run(
                [binary, "--version"],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=10,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ServerLaunchError(f"Cannot execute llama-server binary: {exc}") from exc
        if completed.returncode != 0 and not (completed.stdout or "").strip():
            raise ServerLaunchError("The configured binary did not respond to --version")

    @staticmethod
    def _check_custom_options(binary: str, extra_args: str) -> None:
        """Reject incompatible builds before loading weights; never drop flags."""
        args = _parse_extra_args(extra_args)
        required = set(args) & {
            "--spec-type", "--spec-draft-n-max", "--spec-draft-type-k",
            "--spec-draft-type-v", "--fit",
        }
        if not required:
            return
        try:
            result = subprocess.run(
                [binary, "--help"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, timeout=10, check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ServerLaunchError("Cannot verify custom build options with --help") from exc
        advertised = set(re.findall(r"--[a-zA-Z0-9][a-zA-Z0-9-]*", result.stdout or ""))
        missing = required - advertised
        if result.returncode != 0 or missing:
            raise ServerLaunchError(
                "Configured binary does not advertise required custom options: "
                + ", ".join(sorted(missing or required))
                + ". Use the verified custom build; no arguments or context were changed."
            )
        # An advertised flag is necessary, not sufficient: the binary itself
        # still validates exact enum values during startup, with original logs.

    @staticmethod
    def _endpoint(config: ServerLaunchConfig) -> str:
        host = config.host.strip().strip("[]")
        host = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(host, host)
        if ":" in host:
            host = f"[{host}]"
        return normalize_server_url(f"http://{host}:{config.port}")

    def _wait_ready(self, config: ServerLaunchConfig, seconds: float) -> str:
        from .services import owns_listener

        url = self._endpoint(config)
        host = urlsplit(url).hostname
        deadline = time.monotonic() + seconds
        probe_paths = ("/health", "/v1/models", "/props")
        while time.monotonic() < deadline:
            if not self.is_running:
                if self._log_thread is not None:
                    self._log_thread.join(timeout=2)
                tail = "\n".join(self._logs[-20:]) or "no server output"
                raise ServerLaunchError(f"llama-server exited during startup.\n{tail}")
            pid = getattr(self._process, "pid", None)
            if (
                pid is not None
                and sys.platform.startswith("linux")
                and owns_listener(pid, host, config.port) is not True
            ):
                time.sleep(0.25)
                continue
            for path in probe_paths:
                try:
                    response = self._session.get(url + path, timeout=1.5, allow_redirects=False)
                    if path == "/health" and response.status_code == 503:
                        break  # /models may already return 200 while weights are loading
                    if response.status_code == 200 and self.is_running:
                        self._capture_startup_logs = False
                        return url
                except requests.RequestException:
                    pass
            time.sleep(0.25)
        tail = "\n".join(self._logs[-20:]) or "no server output"
        raise ServerStartupTimeout(f"Timed out waiting for {url}.\n{tail}")

    def _raise_after_failed_start(self, error: ServerLaunchError, retain_on_timeout: bool = False) -> None:
        """Do not leave a failed launch holding the GPU or its TCP port."""

        if retain_on_timeout and isinstance(error, ServerStartupTimeout):
            raise error
        stopped = self.stop(lease_owner=self._lease_owner)
        suffix = (
            "The owned llama-server was stopped to release its GPU memory, system memory, and port. "
            "Increase wait_seconds before trying again."
            if stopped
            else "The owned llama-server is no longer running."
        )
        raise ServerLaunchError(f"{error}\n{suffix}") from error

    def request_diagnostics(self) -> str:
        """Return a compact, safe diagnostic attached to an owned request failure."""

        with self._lock:
            process = self._process
            pid = process.pid if process is not None else None
            returncode = process.poll() if process is not None else None
            state = "running" if self.is_running else "stopped"
            tail = "\n".join(self._logs[-30:]) or "no server output captured"
        return f"owned llama-server diagnostics (pid={pid}, state={state}, returncode={returncode}):\n{tail}"

    def _make_backend(
        self,
        url: str,
        config: ServerLaunchConfig,
        timeout_seconds: float = 120.0,
    ) -> ServerBackend:
        return ServerBackend(
            url,
            timeout_seconds=float(timeout_seconds),
            label="owned llama-server",
            model_path=str(Path(config.model_path).expanduser().resolve()),
            owned_by_workbench=True,
            context_size=config.context_size,
            diagnostic_provider=self.request_diagnostics,
        )

    def start(
        self,
        config: ServerLaunchConfig,
        wait_seconds: float = 60.0,
        cleanup_previous_server: bool = True,
        timeout_seconds: float = 120.0,
        lease_owner: str = "legacy",
        on_spawn: Callable[[int], None] | None = None,
        retain_on_timeout: bool = False,
        validate_custom_options: bool = False,
    ) -> ServerBackend:
        if wait_seconds <= 0:
            raise ValueError("wait_seconds must be positive")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        with self._lock:
            if self._active_requests or (self.is_running and self._lease_owner != lease_owner):
                raise ServerLaunchError("Owned process belongs to another lease or is busy")
            self._lease_owner = lease_owner
            binary = _resolve_binary(config.binary_path)
            fingerprint = config.fingerprint(binary)
            if self.is_running and self._config_fingerprint == fingerprint:
                try:
                    url = self._wait_ready(config, float(wait_seconds))
                except ServerLaunchError as exc:
                    self._raise_after_failed_start(exc, retain_on_timeout)
                return self._make_backend(url, config, timeout_seconds)
            if self._process is not None:
                self.stop(lease_owner=lease_owner)
            # cleanup_previous_server remains an inert compatibility input.
            # Executable names and ports never establish process ownership.
            check_listen_address(config.host, config.port)
            self._probe(binary)
            if validate_custom_options:
                self._check_custom_options(binary, config.extra_args)
            command = self._command_for(binary, config)
            self._logs = []
            self._capture_startup_logs = True
            creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if os.name == "nt" else 0
            try:
                process = subprocess.Popen(
                    command,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    shell=False,
                    start_new_session=os.name != "nt",
                    creationflags=creationflags,
                )
            except OSError as exc:
                raise ServerLaunchError(f"Failed to start llama-server: {exc}") from exc
            self._process = process
            self._instance_token = uuid.uuid4().hex
            if hasattr(os, "pidfd_open") and hasattr(signal, "pidfd_send_signal"):
                try:
                    self._pidfd = os.pidfd_open(process.pid)
                except OSError:
                    self._pidfd = None
            self._config = config
            self._config_fingerprint = fingerprint
            self._binary = binary
            self._command = command
            self._started_at = time.time()
            self._log_thread = threading.Thread(target=self._record_logs, args=(process,), daemon=True)
            self._log_thread.start()
            try:
                if on_spawn is not None:
                    on_spawn(process.pid)
            except Exception:
                self.stop(lease_owner=lease_owner)
                raise
            try:
                url = self._wait_ready(config, float(wait_seconds))
            except ServerLaunchError as exc:
                self._raise_after_failed_start(exc, retain_on_timeout)
            return self._make_backend(url, config, timeout_seconds)

    def acknowledge_dead(self, lease_owner: str) -> None:
        """Clear a pinned execution only after this exact child has exited."""
        with self._lock:
            if self._lease_owner != lease_owner or self.is_running:
                raise ServerLaunchError("Cannot acknowledge a live or foreign process")
            self._active_requests = 0

    def begin_request(self, lease_owner: str) -> None:
        with self._lock:
            if self._lease_owner != lease_owner or not self.is_running:
                raise ServerLaunchError("No live process for this execution lease")
            self._active_requests += 1

    def end_request(self, lease_owner: str) -> None:
        with self._lock:
            if self._lease_owner != lease_owner or self._active_requests < 1:
                raise ServerLaunchError("Execution lease mismatch")
            self._active_requests -= 1

    def stop(self, lease_owner: str = "legacy") -> bool:
        """Stop only the exact process started by this object."""
        with self._lock:
            if self._lease_owner != lease_owner or self._active_requests:
                raise ServerLaunchError("Cannot stop another caller lease or an active request")
            process = self._process
            if process is None:
                return False
            if process.poll() is None:
                self._signal_process(process, signal.SIGTERM)
                try:
                    process.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    self._signal_process(process, getattr(signal, "SIGKILL", None))
                    process.wait(timeout=4)
            if self._log_thread is not None:
                self._log_thread.join(timeout=2)
            if self._pidfd is not None:
                os.close(self._pidfd)
                self._pidfd = None
            self._process = None
            self._instance_token = None
            self._config_fingerprint = ""
            self._config = None
            self._binary = ""
            self._command = []
            self._started_at = None
            return True

    def _signal_process(self, process, signum):
        if self._pidfd is not None:
            try:
                signal.pidfd_send_signal(self._pidfd, signum)
            except ProcessLookupError:
                pass
        elif signum == signal.SIGTERM:
            process.terminate()
        else:
            process.kill()

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "owner": "ComfyUI-Llama-Workbench",
                "running": self.is_running,
                "pid": self._process.pid if self._process is not None else None,
                "returncode": self._process.poll() if self._process is not None else None,
                "started_at": self._started_at,
                "binary": self._binary or None,
                "lease_owner": self._lease_owner,
                "active_requests": self._active_requests,
                "log_tail": self._logs[-30:],
            }


OWNED_SERVER = OwnedServer()
