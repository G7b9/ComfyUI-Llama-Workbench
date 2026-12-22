"""Administrator-registered OpenAI endpoints and foreground script instances."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, fields
from functools import partial
import ipaddress
import logging
import math
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time
from urllib.parse import urlsplit, urlunsplit
import uuid

import requests

from .backend import ServerBackend
from .process import ServerLaunchError, ServerStartupTimeout


class _DirectSession(requests.Session):
    def request(self, *args, **kwargs):
        # A configured endpoint cannot redirect a request body to another host.
        kwargs["allow_redirects"] = False
        return super().request(*args, **kwargs)


def _pidfd_api():
    unsupported = "Managed script services require Linux pidfd support"
    if not sys.platform.startswith("linux"):
        raise ServerLaunchError(unsupported)
    if hasattr(os, "pidfd_open") and hasattr(signal, "pidfd_send_signal"):
        return os.pidfd_open, signal.pidfd_send_signal
    libc = ctypes.CDLL(None, use_errno=True)
    if hasattr(libc, "pidfd_open") and hasattr(libc, "pidfd_send_signal"):
        open_pidfd, send_pidfd = libc.pidfd_open, libc.pidfd_send_signal
        open_pidfd.argtypes = (ctypes.c_int, ctypes.c_uint)
        send_pidfd.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint)
    elif (
        hasattr(libc, "syscall") and ctypes.sizeof(ctypes.c_void_p) == 8
        and os.uname().machine in {"x86_64", "aarch64"}
    ):
        # These LP64 Linux syscall numbers come from asm/unistd_64.h (x86_64)
        # and asm-generic/unistd.h (aarch64). Never infer the ABI on other hosts.
        libc.syscall.argtypes = (ctypes.c_long,)
        libc.syscall.restype = ctypes.c_long
        open_pidfd = partial(libc.syscall, 434)
        send_pidfd = partial(libc.syscall, 424)
    else:
        raise ServerLaunchError(unsupported)

    def open_handle(pid):
        result = open_pidfd(pid, 0)
        if result < 0:
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error))
        return result

    def send_signal(fd, value):
        if send_pidfd(fd, value, None, 0) < 0:
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error))

    return open_handle, send_signal


@dataclass(frozen=True, slots=True)
class ServiceConfig:
    runtime: str
    base_url: str
    protocol: str = "openai"
    display_name: str = ""
    bind_host: str = ""
    start_script: str = ""
    stop_script: str = ""
    working_directory: str = ""
    health_path: str = ""
    api_key_env: str = ""
    switch_lock: str = ""
    startup_timeout: float = 300
    shutdown_timeout: float = 30
    idle_timeout: float | None = None
    managed: bool | None = None
    auto_start: bool | None = None
    auto_unload: bool | None = None
    resource_group: str = "local"

    def __post_init__(self):
        if self.runtime not in {"script", "external"} or self.protocol != "openai":
            raise ValueError("service runtime must be script or external and protocol must be openai")
        if self.resource_group not in {"local", "remote"}:
            raise ValueError("resource_group must be local or remote")
        script = self.runtime == "script"
        url = urlsplit(self.base_url.strip())
        if (
            url.scheme not in {"http", "https"} or not url.hostname
            or url.username is not None or url.password is not None
            or url.query or url.fragment or url.port == 0
        ):
            raise ValueError("base_url must be an HTTP(S) endpoint without credentials, query or fragment")
        path = url.path.rstrip("/")
        if path.endswith("/v1"):
            path = path[:-3]
        if path and not re.fullmatch(r"(?:/[A-Za-z0-9_~-]+)+", path):
            raise ValueError("invalid service base URL path")
        object.__setattr__(self, "base_url", urlunsplit((url.scheme, url.netloc, path, "", "")))
        for key in ("managed", "auto_start", "auto_unload"):
            value = getattr(self, key)
            if value is None:
                object.__setattr__(self, key, script)
            elif type(value) is not bool or (not script and value) or (key == "managed" and not value):
                raise ValueError(f"{key} conflicts with {self.runtime} runtime")
        for key in ("start_script", "stop_script", "working_directory", "switch_lock"):
            value = getattr(self, key)
            if value and (not script or not Path(value).is_absolute() or "\0" in value):
                raise ValueError(f"{key} must be an absolute path registered for a script service")
        if script:
            try:
                endpoint_ip = ipaddress.ip_address(url.hostname)
                bind = ipaddress.ip_address(self.bind_host or url.hostname)
            except ValueError as exc:
                raise ValueError("script endpoints and bind_host must be numeric local addresses") from exc
            if (
                self.resource_group != "local"
                or not self.start_script or not self.working_directory
                or endpoint_ip.is_unspecified or endpoint_ip.is_multicast
                or endpoint_ip.version != bind.version
                or (endpoint_ip != bind and not bind.is_unspecified)
            ):
                raise ValueError("script service requires local endpoint, matching bind, start script and cwd")
            object.__setattr__(self, "bind_host", str(bind))
        elif self.bind_host or self.health_path:
            raise ValueError("external service cannot declare a managed bind or health path")
        if self.health_path and not re.fullmatch(r"(?:/[A-Za-z0-9_~-]+)+", self.health_path):
            raise ValueError("health_path must be a relative endpoint path starting with /")
        if self.api_key_env and not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", self.api_key_env):
            raise ValueError("api_key_env must name a server environment variable")
        limits = [(self.startup_timeout, 1, 1800), (self.shutdown_timeout, 1, 300)]
        if self.idle_timeout is not None:
            limits.append((self.idle_timeout, 0, 86400))
        for value, low, high in limits:
            if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
                raise ValueError("service timeout is outside its finite allowed range")
        if not isinstance(self.display_name, str) or len(self.display_name) > 128:
            raise ValueError("invalid service display_name")

    @property
    def host(self):
        return urlsplit(self.base_url).hostname

    @property
    def port(self):
        url = urlsplit(self.base_url)
        return url.port or (443 if url.scheme == "https" else 80)


@dataclass(frozen=True, slots=True)
class ServiceProfile:
    service: ServiceConfig
    service_id: str
    profile_id: str
    model_alias: str
    context_size: int
    display_name: str = ""
    start_args: tuple[str, ...] = ()
    vision: bool | None = None
    token_count_method: str | None = None

    def __post_init__(self):
        if (
            not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.:/@-]{0,255}", self.model_alias)
            or self.model_alias.startswith("file:")
            or any(part in {"", ".", ".."} for part in self.model_alias.split("/"))
        ):
            raise ValueError("invalid model_alias")
        if type(self.context_size) is not int or self.context_size < 1:
            raise ValueError("context_size must be a positive integer")
        if self.vision is not None and type(self.vision) is not bool:
            raise ValueError("vision must be boolean or null")
        if self.token_count_method not in {None, "apply_template"}:
            raise ValueError("token_count_method must be apply_template or null")
        if (
            not isinstance(self.start_args, (list, tuple)) or len(self.start_args) > 128
            or any(not isinstance(arg, str) or len(arg) > 4096 or "\0" in arg for arg in self.start_args)
            or (self.start_args and not self.service.managed)
        ):
            raise ValueError("start_args must be a bounded argv array for a script service")
        object.__setattr__(self, "start_args", tuple(self.start_args))
        if not isinstance(self.display_name, str) or len(self.display_name) > 128:
            raise ValueError("invalid profile display_name")
        if not self.display_name:
            object.__setattr__(self, "display_name", self.service.display_name or self.profile_id)

    @property
    def engine(self):
        return self.service.runtime

    @property
    def protocol(self):
        return self.service.protocol

    @property
    def resource_group(self):
        return self.service.resource_group

    @property
    def managed(self):
        return self.service.managed

    @property
    def auto_start(self):
        return self.service.auto_start

    @property
    def auto_unload(self):
        return self.service.auto_unload

    @property
    def startup_timeout_seconds(self):
        return self.service.startup_timeout

    @property
    def idle_timeout(self):
        return self.service.idle_timeout

    @property
    def switch_lock(self):
        return self.service.switch_lock

    @property
    def api_key_env(self):
        return self.service.api_key_env

    @property
    def host(self):
        return self.service.host

    @property
    def port(self):
        return self.service.port

    @property
    def base_url(self):
        return self.service.base_url


def parse_service_profiles(services, profiles):
    """Compile trusted definitions. The caller handles legacy profile records."""
    if not isinstance(services, dict) or not isinstance(profiles, dict):
        raise ValueError("services and profiles must be objects")
    registry = {}
    for name, definition in services.items():
        if not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", name) or not isinstance(definition, dict):
            raise ValueError("invalid service definition")
        registry[name] = ServiceConfig(**definition)
    result = {}
    allowed = {field.name for field in fields(ServiceProfile)} - {"service", "service_id", "profile_id"}
    for profile_id, definition in profiles.items():
        if not isinstance(definition, dict):
            raise ValueError("profile must be an object")
        if "service" not in definition:
            continue
        service_id = definition["service"]
        if (
            not isinstance(service_id, str) or service_id not in registry
            or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", profile_id)
            or set(definition) - allowed - {"service"}
        ):
            raise ValueError("invalid service profile or unknown service")
        result[profile_id] = ServiceProfile(
            registry[service_id], service_id, profile_id,
            **{k: v for k, v in definition.items() if k != "service"},
        )
    return result


def _process_generation(pid):
    path = Path(f"/proc/{pid}/stat")
    info = path.read_text().rsplit(")", 1)[1].split()
    return info[0], info[3], info[19]  # state, session ID, start ticks


def _boot_id():
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()


def script_observation(identity):
    """Use the exact process generation and preserve an unknown live session."""
    try:
        boot = _boot_id()
        pid = identity["pid"]
        if not boot or identity.get("boot_id") in {None, "", "unknown"} or type(pid) is not int or pid <= 0:
            return "unknown"
        if boot != identity["boot_id"]:
            return "stopped"
        try:
            state, session, start_ticks = _process_generation(pid)
            if start_ticks == identity["start_ticks"] and state not in {"Z", "X"}:
                return "running" if session == str(pid) else "unknown"
        except FileNotFoundError:
            pass
        # A script violating the foreground exec contract may fork children.
        # Never signal an unrecorded child or clear the lease while one remains.
        for process in Path("/proc").iterdir():
            if process.name.isdecimal() and process.name != str(pid):
                try:
                    state, session, _ = _process_generation(process.name)
                except FileNotFoundError:
                    continue
                if session == str(pid) and state not in {"Z", "X"}:
                    return "unknown"
        return "stopped"
    except (OSError, ValueError, TypeError, KeyError, IndexError):
        return "unknown"


def _socket_address(hex_address, family):
    raw = bytes.fromhex(hex_address)
    if sys.byteorder == "little":
        raw = b"".join(raw[offset:offset + 4][::-1] for offset in range(0, len(raw), 4))
    return ipaddress.ip_address(socket.inet_ntop(family, raw))


def owns_listener(pid, host, port):
    """Check which process owns matching Linux listening sockets without connecting."""
    if not sys.platform.startswith("linux"):
        return None
    exact_family, mapped_family = set(), set()
    try:
        if not os.path.samefile("/proc/self/ns/net", f"/proc/{pid}/ns/net"):
            return False
        targets = {
            ipaddress.ip_address(result[4][0])
            for result in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        }
        for family, table in ((socket.AF_INET, "tcp"), (socket.AF_INET6, "tcp6")):
            try:
                lines = Path(f"/proc/{pid}/net/{table}").read_text().splitlines()[1:]
            except FileNotFoundError:
                if not Path(f"/proc/{pid}").exists():
                    return False
                if family == socket.AF_INET6:
                    continue
                return None
            for line in lines:
                data = line.split()
                if data[3] != "0A":
                    continue
                ip_hex, port_hex = data[1].split(":")
                if int(port_hex, 16) != port:
                    continue
                address = _socket_address(ip_hex, family)
                for target in targets:
                    if address == target or (
                        address.is_unspecified and address.version == target.version
                    ):
                        exact_family.add(data[9])
                    elif target.version == 4 and isinstance(address, ipaddress.IPv6Address) and (
                        address.is_unspecified or address.ipv4_mapped == target
                    ):
                        mapped_family.add(data[9])
        matches = exact_family or mapped_family
        if not matches:
            return False
        owned = set()
        for fd in Path(f"/proc/{pid}/fd").iterdir():
            try:
                destination = os.readlink(fd)
            except FileNotFoundError:
                continue
            if destination.startswith("socket:["):
                owned.add(destination[8:-1])
        return matches <= owned
    except (OSError, ValueError, IndexError):
        return None


def probe_model(config, backend, timeout=3):
    """Validate the registered alias and any advertised context in /v1/models."""
    response = backend._session.get(backend.server_url + "/v1/models", timeout=timeout)
    if response.status_code != 200:
        raise ServerLaunchError(f"OpenAI model discovery returned HTTP {response.status_code}")
    body = response.json()
    models = body.get("data") if isinstance(body, dict) else None
    if not isinstance(models, list):
        raise ServerLaunchError("Invalid OpenAI model directory")
    matches = [item for item in models if isinstance(item, dict) and item.get("id") == config.model_alias]
    if len(matches) != 1:
        raise ServerLaunchError(f"OpenAI endpoint did not uniquely advertise model alias {config.model_alias}")
    available_context = None
    for field in ("context_length", "max_model_len"):
        if field in matches[0]:
            available_context = matches[0][field]
            if type(available_context) is not int or available_context != config.context_size:
                raise ServerLaunchError("OpenAI model context differs from the registered profile")
    return config.model_alias, available_context


class ExternalService:
    """A client for an independently managed endpoint."""

    @staticmethod
    def is_running_for(config):
        return False  # never a local resident lease

    @staticmethod
    def backend(config, timeout=3600):
        backend = ServerBackend(
            config.base_url, api_key_env=config.api_key_env, model_name=config.model_alias,
            label="registered OpenAI endpoint", context_size=config.context_size,
            strict_transport=True, _session=_DirectSession(), timeout_seconds=timeout,
        )
        backend._session.headers.update(backend._headers())
        return backend


class GenericScriptService:
    """A Linux process whose trusted launch script execs the API server."""

    def __init__(self):
        self.config = self.owner = self.process = self.pidfd = self.generation = None
        self.send_signal = None
        self.active = 0

    def identity(self):
        if self.generation is None:
            raise ServerLaunchError("Managed script process generation unconfirmed")
        return dict(self.generation)

    def status(self):
        return {"engine": "script", "pid": self.process.pid if self.process else None,
                "running": self.generation is not None and script_observation(self.generation) == "running",
                "active_requests": self.active}

    def is_running_for(self, config):
        return config == self.config and self.status()["running"]

    def _owns_endpoint(self):
        return self.status()["running"] and owns_listener(
            self.process.pid, self.config.host, self.config.port
        ) is True

    def _environment(self):
        config = self.config
        env = {
            key: os.environ[key]
            for key in ("PATH", "HOME", "LANG", "LC_ALL", "CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH")
            if key in os.environ
        }
        env.update(
            LWB_PROFILE_ID=config.profile_id, LWB_MODEL_ALIAS=config.model_alias,
            LWB_CONTEXT_SIZE=str(config.context_size), LWB_BASE_URL=config.base_url + "/v1",
            LWB_BIND_HOST=config.service.bind_host, LWB_PORT=str(config.port),
        )
        if config.api_key_env and config.api_key_env in os.environ:
            env[config.api_key_env] = os.environ[config.api_key_env]
        return env

    def _clear(self):
        if self.pidfd is not None:
            os.close(self.pidfd)
        self.__init__()

    def _stop_exact(self, use_script):
        config, process = self.config, self.process
        if process.poll() is None and self.pidfd is None:
            raise ServerLaunchError("Managed script pidfd unavailable; lease retained")
        deadline = time.monotonic() + config.service.shutdown_timeout
        if process.poll() is None:
            graceful = False
            if use_script and config.service.stop_script and self._owns_endpoint():
                env = self._environment()
                env.update(LWB_INSTANCE_ID=self.generation["instance_id"], LWB_PIDFD=str(self.pidfd))
                try:
                    subprocess.run(
                        [config.service.stop_script], cwd=config.service.working_directory,
                        env=env, pass_fds=(self.pidfd,), stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                        timeout=config.service.shutdown_timeout / 2, check=True,
                    )
                    graceful = True
                except (OSError, subprocess.SubprocessError):
                    logging.warning("[Llama Workbench] Managed script stop hook failed; signaling owned instance")
            if not graceful:
                try:
                    self.send_signal(self.pidfd, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            try:
                process.wait(timeout=max(0.1, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                try:
                    self.send_signal(self.pidfd, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired as exc:
                    raise ServerLaunchError("Managed script process exit unconfirmed") from exc
        if self.generation is None or script_observation(self.generation) != "stopped":
            raise ServerLaunchError("Managed script session exit unconfirmed; lease retained")
        logging.info("[Llama Workbench] Stopped managed script profile %s", config.profile_id)
        self._clear()

    def _validate_start(self, backend, deadline):
        config = self.config
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise ServerLaunchError("Managed launch script exited before the service was ready")
            if self._owns_endpoint():
                timeout = min(2, deadline - time.monotonic())
                if timeout <= 0:
                    break
                try:
                    if config.service.health_path:
                        response = backend._session.get(
                            backend.server_url + config.service.health_path, timeout=timeout
                        )
                        if response.status_code != 200:
                            time.sleep(0.1)
                            continue
                    probe_model(config, backend, timeout=timeout)
                    if self._owns_endpoint():
                        return
                except (requests.RequestException, ValueError):
                    pass
            time.sleep(0.1)
        raise ServerLaunchError("Managed script readiness timed out")

    def start(self, config, lease_owner, on_identity=None, gate_fd=None, **kwargs):
        backend = ExternalService.backend(config, kwargs.get("timeout_seconds", 3600))
        try:
            if self.process is not None:
                if self.owner != lease_owner or not self.is_running_for(config) or self.active:
                    raise ServerLaunchError("Managed script lease or profile differs")
                if not self._owns_endpoint():
                    raise ServerLaunchError("Managed script no longer owns the registered endpoint")
                probe_model(config, backend)
                return backend
            open_handle, self.send_signal = _pidfd_api()
            try:
                os.close(open_handle(os.getpid()))
            except OSError as exc:
                raise ServerLaunchError("Managed script services require usable process handles") from exc
            from .process import check_listen_address
            check_listen_address(config.service.bind_host, config.port)
            if config.service.bind_host != config.host:
                check_listen_address(config.host, config.port)
            self.owner, self.config = lease_owner, config
            env = self._environment()
            descriptors = ()
            if gate_fd is not None:
                descriptors = (gate_fd,)
                env["LWB_GPU_LOCK_FD"] = str(gate_fd)
            boot = _boot_id()
            try:
                self.process = subprocess.Popen(
                    [config.service.start_script, *config.start_args], env=env, pass_fds=descriptors,
                    cwd=config.service.working_directory, stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
                )
            except OSError as exc:
                self._clear()
                raise ServerLaunchError("Could not execute registered launch script") from exc
            try:
                pid = self.process.pid
                _, session, start_ticks = _process_generation(pid)
                if session != str(pid):
                    raise ServerLaunchError("Launch script session identity unconfirmed")
                self.generation = {
                    "kind": "script", "instance_id": uuid.uuid4().hex, "pid": pid,
                    "boot_id": boot, "start_ticks": start_ticks, "ownership": "workbench_created",
                }
                self.pidfd = open_handle(pid)
                if on_identity:
                    on_identity(self.identity())
                self._validate_start(
                    backend, time.monotonic() + kwargs.get("wait_seconds", config.startup_timeout_seconds)
                )
            except Exception as exc:
                try:
                    self._stop_exact(use_script=False)
                except (ServerLaunchError, OSError) as cleanup:
                    raise ServerStartupTimeout("Managed script launch failed; exact instance lease retained") from cleanup
                if isinstance(exc, ServerLaunchError):
                    raise
                raise ServerLaunchError("Could not verify managed script startup") from exc
            logging.info("[Llama Workbench] Ready managed script profile %s", config.profile_id)
            return backend
        except BaseException:
            backend._session.close()
            raise

    def begin_request(self, owner):
        if owner != self.owner or self.active or not self._owns_endpoint():
            raise ServerLaunchError("Managed script execution lease or endpoint identity differs")
        self.active = 1

    def end_request(self, owner):
        if owner != self.owner or self.active != 1:
            raise ServerLaunchError("Managed script execution lease differs")
        self.active = 0

    def acknowledge_dead(self, owner):
        if self.process is None:
            return  # the exact process was reaped before a failed GPU handoff
        if owner != self.owner or script_observation(self.identity()) != "stopped":
            raise ServerLaunchError("Managed script session exit unconfirmed")
        self.process.poll()
        self._clear()

    def stop(self, lease_owner):
        if lease_owner != self.owner or self.active:
            raise ServerLaunchError("Cannot stop active or foreign script service")
        self._stop_exact(use_script=True)
        return True
