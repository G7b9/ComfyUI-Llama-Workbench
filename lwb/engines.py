"""Administrator-selected lifecycle adapters; no launcher or arbitrary Docker argv.

The caller holds ExecutionGate before any lifecycle or GPU operation. A resident
lease pins its flock, excluding cooperating external launchers between requests.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
from urllib.parse import urlsplit
import uuid

import requests

from .backend import ServerBackend
from .process import ServerLaunchError, ServerStartupTimeout, check_listen_address, process_observation
from .services import ExternalService, GenericScriptService, ServiceProfile


def digest_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def fingerprint(config):
    return hashlib.sha256(json.dumps(asdict(config), sort_keys=True).encode()).hexdigest()


def verify_model_metadata(config, models, props, *, expected_context=None):
    """Verify the legacy adapters' OpenAI model identity and observed context."""
    entries = models.get("data") if isinstance(models, dict) else None
    first = entries[0] if isinstance(entries, list) and entries else None
    model_id = first.get("id") if isinstance(first, dict) else None
    if not isinstance(model_id, str) or not model_id:
        raise ValueError("server did not disclose a model ID")
    alias = getattr(config, "model_alias", "")
    if alias and model_id != alias:
        raise ValueError("server model ID differs from the configured model alias")
    if not isinstance(props, dict):
        raise ValueError("server did not disclose actual n_ctx")
    if isinstance(config, NInferProfile) and props.get("backend") != "ninfer":
        raise ValueError("server did not confirm the NInfer backend identity")
    defaults = props.get("default_generation_settings")
    actual_ctx = defaults.get("n_ctx") if isinstance(defaults, dict) else None
    if type(actual_ctx) is not int or actual_ctx <= 0:
        raise ValueError("server did not disclose actual n_ctx")
    if expected_context is None:
        expected_context = config.context_size
    if actual_ctx != expected_context:
        raise ValueError(
            f"actual n_ctx={actual_ctx} differs from requested {expected_context}; refusing fallback"
        )
    return model_id, actual_ctx


def container_process(pid, command):
    try:
        root = Path(f"/proc/{pid}")
        argv = root.joinpath("cmdline").read_bytes().rstrip(b"\0").split(b"\0")
        stat = root.joinpath("stat").read_text().rsplit(")", 1)[1].split()
        if [value.decode() for value in argv] != command or stat[0] == "Z":
            raise ServerLaunchError("Container process command differs; preserved")
        return {
            "pid": pid,
            "start_ticks": stat[19],
            "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
        }
    except (OSError, IndexError, UnicodeError) as exc:
        raise ServerLaunchError("Container process generation unconfirmed; preserved") from exc


class ExecutionGate:
    """Order: in-process RLock -> shared deployment flock -> adapter lock.

    Never wait for an external launcher while owning the native worker. Fail
    closed instead. Keep flock for the resident model and unknown outcomes.
    """

    def __init__(self, filename=None):
        self.lock = threading.RLock()
        self.filename = filename
        self.file = None
        self.depth = 0
        self.pinned = False

    def acquire(self, blocking=True):
        if not self.lock.acquire(blocking=blocking):
            return False
        try:
            if self.filename and self.file is None:
                import fcntl

                handle = open(self.filename, "a")
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    handle.close()
                    if not blocking:
                        self.lock.release()
                        return False
                    raise
                except BaseException:
                    handle.close()
                    raise
                self.file = handle
            self.depth += 1
            return True
        except BaseException:
            self.lock.release()
            raise

    def pin(self):
        self.pinned = True

    def unpin(self):
        self.pinned = False

    def release(self):
        self.depth -= 1
        if self.depth == 0 and not self.pinned and self.file:
            self.file.close()
            self.file = None
        self.lock.release()

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *args):
        self.release()


@dataclass(frozen=True, slots=True)
class NInferProfile:
    engine: str
    model_path: str
    model_sha256: str
    runtime_directory: str
    binary_sha256: str
    image_id: str
    toolkit_directory: str
    switch_lock: str
    host: str = "127.0.0.1"
    port: int = 18200
    context_size: int = 262144
    kvmem_budget: int = 98304
    kvmem_gen_reserve: int = 16384
    kvmem_host_mib: int = 12288
    startup_timeout_seconds: float = 600
    model_alias: str = "ninfer-gsq-27b"
    api_key_env: str = ""
    adopt_container_id: str = ""
    structured_output_keywords: tuple[str, ...] = ()

    def __post_init__(self):
        from .structured import check_capability_config
        check_capability_config(self)
        if self.engine != "ninfer":
            raise ValueError("NInfer engine must be ninfer")
        for name in ("model_sha256", "binary_sha256"):
            if not re.fullmatch(r"[a-f0-9]{64}", getattr(self, name)):
                raise ValueError(f"{name} must be a pinned SHA256")
        if not re.fullmatch(r"sha256:[a-f0-9]{64}", self.image_id):
            raise ValueError("image_id must be immutable sha256, not a Docker tag")
        if self.adopt_container_id and not re.fullmatch(r"[a-f0-9]{64}", self.adopt_container_id):
            raise ValueError("adoption requires a complete administrator-authorized container ID")
        for name in ("model_path", "runtime_directory", "toolkit_directory", "switch_lock"):
            if not Path(getattr(self, name)).is_absolute() or "," in getattr(self, name):
                raise ValueError(f"{name} must be an absolute path without mount separators")
        if Path(self.model_path).suffix != ".ninfer":
            raise ValueError("NInfer model_path must be .ninfer")
        if self.host != "127.0.0.1":
            raise ValueError("NInfer Docker publish must bind 127.0.0.1")
        for name, low, high in (
            ("port", 1, 65535),
            ("context_size", 512, 262144),
            ("kvmem_budget", 512, 262144),
            ("kvmem_gen_reserve", 1, 262144),
            ("kvmem_host_mib", 1, 12288),
        ):
            value = getattr(self, name)
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"invalid {name}")
        if self.kvmem_budget + self.kvmem_gen_reserve > self.context_size:
            raise ValueError("physical KV pool must not exceed logical context")
        value = self.startup_timeout_seconds
        if type(value) not in (int, float) or not math.isfinite(value) or not 1 <= value <= 1800:
            raise ValueError("startup_timeout_seconds must be in [1, 1800]")
        if not self.switch_lock or not self.model_alias or self.model_alias.startswith("-"):
            raise ValueError("switch_lock and model_alias are required")

    def command(self):
        return [
            "/runtime/ninfer-serve",
            "/models/" + Path(self.model_path).name,
            "--host",
            "0.0.0.0",
            "--port",
            "8080",
            "--model-id",
            self.model_alias,
            "--max-context",
            str(self.context_size),
            "--kv-dtype",
            "rk8v4",
            "--gdn-state-fp16",
            "--max-concurrency",
            "1",
            "--spec",
            "mtp",
            "--draft-tokens",
            "3",
            "--ngram-draft-tokens",
            "0",
            "--prefill-chunk",
            "256",
            "--structured-output",
            "--vision",
            "--vision-residency",
            "resident",
            "--vision-max-merged",
            "4096",
            "--kvmem-budget",
            str(self.kvmem_budget),
            "--kvmem-gen-reserve",
            str(self.kvmem_gen_reserve),
            "--kvmem-host-mib",
            str(self.kvmem_host_mib),
            "--kvmem-sessions",
            "1",
            "--kvmem-recent-tokens",
            "1024",
            "--kvmem-score-agg",
            "mean",
            "--kvmem-action-lrfu",
            "--kvmem-lrfu-lambda",
            "0.50",
            "--kvmem-lrfu-top-frac",
            "0.90",
        ]


def docker(*args):
    result = subprocess.run(["docker", *args], capture_output=True, text=True, timeout=90)
    if result.returncode:
        raise ServerLaunchError("Docker operation failed: " + result.stderr[:600])
    return result.stdout.strip()


def inspect_container(cid):
    if not isinstance(cid, str) or not re.fullmatch(r"[a-f0-9]{64}", cid):
        raise ServerLaunchError("Docker identity requires a complete container ID")
    # Only a definitive not-found from a functioning daemon proves absence.
    result = subprocess.run(
        ["docker", "inspect", "--type", "container", cid],
        capture_output=True, text=True, timeout=30,
    )
    if result.returncode:
        if "No such object:" in result.stderr or "No such container:" in result.stderr:
            return None
        raise ServerLaunchError("Docker identity query unavailable")
    return json.loads(result.stdout)[0]


def container_dead(identity):
    return container_observation(identity) == "stopped"


def container_observation(identity):
    try:
        current = inspect_container(identity["container_id"])
        if current is None:
            return "stopped"
        state = current["State"]
        if current["Id"] != identity["container_id"] or state.get("Restarting"):
            return "unknown"
        if state["Status"] in {"exited", "dead", "created"} and not state["Running"]:
            if state["Status"] == "created" and identity.get("startup_pending"):
                return "unknown"
            return "stopped"
        if (
            state["Running"]
            and state["Status"] == "running"
            and not identity.get("startup_pending")
            and identity.get("started_at") == state["StartedAt"]
            and identity.get("pid") == state["Pid"]
            and identity.get("image_id") == current["Image"]
        ):
            return "running"
        return "unknown"
    except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError, ServerLaunchError):
        return "unknown"


def gpu_occupants():
    try:
        result = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_gpu_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
        if result.returncode:
            return []
        occupants = []
        for line in result.stdout.strip().splitlines():
            pid, name, used = (part.strip() for part in line.split(",", 2))
            if int(pid) != os.getpid() or int(used) > 2048:
                occupants.append({"pid": int(pid), "process": Path(name).name, "used_mib": int(used)})
        return occupants
    except (OSError, ValueError, subprocess.SubprocessError):
        return []


class GPUOccupied(ServerLaunchError):
    pass


def gpu_clear(allowed_pid=None):
    """Reject unknown compute occupants; allow only ComfyUI's bounded CUDA context."""
    result = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        timeout=20,
    )
    if result.returncode:
        raise ServerLaunchError("GPU occupancy unavailable; refusing model load/handoff")
    for line in result.stdout.strip().splitlines():
        pid, used = [int(value.strip()) for value in line.split(",")]
        if pid != (allowed_pid or os.getpid()) or used > 2048:
            raise GPUOccupied(f"GPU compute allocation: PID {pid}, {used} MiB")
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        timeout=20,
    )
    if result.returncode:
        raise ServerLaunchError("GPU memory occupancy unavailable")
    if any(int(v) > 2048 for v in result.stdout.strip().splitlines()):
        raise GPUOccupied("GPU memory handoff incomplete: " + result.stdout.strip() + " MiB")


class NInferDocker:
    def __init__(self):
        self.config = None
        self.cid = None
        self.generation = None
        self.owner = None
        self.active = 0
        self.provenance = None
        self.pid_generation = None

    def verify(self, allow_missing=False):
        c = inspect_container(self.cid)
        p = self.config
        if c is None:
            if allow_missing:
                return None
            raise ServerLaunchError("Managed container disappeared")
        mounts = {m["Destination"]: (m["Source"], m["RW"]) for m in c["Mounts"]}
        expected = {
            "/runtime": (p.runtime_directory, False),
            "/models": (str(Path(p.model_path).parent), False),
            "/toolkit": (p.toolkit_directory, False),
        }
        host = c["HostConfig"]
        ports = host.get("PortBindings", {})
        expected_ports = {"8080/tcp": [{"HostIp": p.host, "HostPort": str(p.port)}]}
        environment = dict(value.split("=", 1) for value in c["Config"].get("Env", []))
        if (
            c["Id"] != self.cid
            or c["Image"] != p.image_id
            or c["Config"]["Cmd"] != p.command()
            or c["Config"].get("Entrypoint") not in (None, [])
            or mounts != expected
            or host.get("Privileged")
            or host.get("CapAdd")
            or host.get("Devices")
            or host.get("Runtime") != "nvidia"
            or host.get("NetworkMode") != "bridge"
            or host.get("VolumesFrom")
            or host.get("SecurityOpt")
            or set(environment)
            - {"PATH", "NVIDIA_VISIBLE_DEVICES", "KVMEM_WINDOW_TRACE", "LD_LIBRARY_PATH"}
            or environment.get("NVIDIA_VISIBLE_DEVICES") != "0"
            or environment.get("KVMEM_WINDOW_TRACE") != "1"
            or environment.get("LD_LIBRARY_PATH") != "/toolkit/lib64"
            or host.get("PidMode")
            or host.get("IpcMode") == "host"
            or host.get("RestartPolicy", {}).get("Name") not in ("", "no")
            or ports != expected_ports
            or (
                c["State"]["Running"]
                and c.get("NetworkSettings", {}).get("Ports") != expected_ports
            )
            or c["Config"]["User"] != f"{os.getuid()}:{os.getgid()}"
        ):
            raise ServerLaunchError("Container ID/image/configuration mismatch; preserved")
        if self.generation is not None and c["State"]["StartedAt"] != self.generation:
            raise ServerLaunchError("Container generation changed; preserved")
        if c["State"]["Running"] and self.pid_generation is not None:
            if container_process(c["State"]["Pid"], p.command()) != self.pid_generation:
                raise ServerLaunchError("Container PID generation changed; preserved")
        return c

    def identity(self):
        c = self.verify()
        return {
            "kind": "docker",
            "container_id": self.cid,
            "image_id": c["Image"],
            "started_at": c["State"]["StartedAt"],
            "pid": c["State"]["Pid"],
            "config_fingerprint": fingerprint(self.config),
            "ownership": self.provenance,
            "startup_pending": self.generation is None,
            "pid_generation": self.pid_generation,
        }

    def is_running_for(self, config):
        return self.config == config and bool(self.cid) and self.verify()["State"]["Running"]

    def backend(self, timeout=3600):
        p = self.config
        return ServerBackend(
            f"http://{p.host}:{p.port}",
            api_key_env=p.api_key_env,
            timeout_seconds=timeout,
            model_name=p.model_alias,
            model_path=p.model_path,
            context_size=p.context_size,
            label="managed NInfer",
            strict_transport=True,
        )

    def idle(self):
        backend = self.backend()
        try:
            r = backend._session.get(
                backend.server_url + "/stats", timeout=15, headers=backend._headers(),
                allow_redirects=False,
            )
            r.raise_for_status()
            stats = r.json()
        finally:
            backend._session.close()
        depth = stats.get("queue", {}).get("depth")
        state = stats.get("scheduler")
        if (
            type(depth) is not int
            or depth != 0
            or not isinstance(state, dict)
            or not state
            or any(type(v) is not int or v != 0 for v in state.values())
        ):
            raise ServerLaunchError("NInfer idle state unconfirmed; lease retained")

    def start(self, config, lease_owner, on_spawn=None, on_identity=None, **kwargs):
        if self.cid:
            if self.owner != lease_owner or not self.is_running_for(config):
                raise ServerLaunchError("NInfer lease/configuration mismatch")
            self.idle()
            return self.backend(kwargs.get("timeout_seconds", 3600))
        for path, sha in (
            (config.model_path, config.model_sha256),
            (str(Path(config.runtime_directory) / "ninfer-serve"), config.binary_sha256),
        ):
            if digest_file(path) != sha:
                raise ServerLaunchError("NInfer artifact SHA256 mismatch")
        self.config, self.owner = config, lease_owner
        if config.adopt_container_id:
            self.cid = config.adopt_container_id
            self.provenance = "administrator_adopted"
            try:
                c = self.verify()
                if not c["State"]["Running"]:
                    raise ServerLaunchError(
                        "Adoption requires a live instance; stopped containers preserved"
                    )
                self.generation = c["State"]["StartedAt"]
                self.pid_generation = container_process(c["State"]["Pid"], config.command())
                self.idle()
            except Exception:
                self.__init__()
                raise
            if on_identity:
                on_identity(self.identity())
        else:
            gpu_clear()
            check_listen_address(config.host, config.port)
            name = "lwb-ninfer-" + uuid.uuid4().hex
            self.cid = docker(
                "create",
                "--name",
                name,
                "--label",
                "lwb.managed=" + name,
                "--runtime=nvidia",
                "--env",
                "NVIDIA_VISIBLE_DEVICES=0",
                "--env",
                "KVMEM_WINDOW_TRACE=1",
                "--env",
                "LD_LIBRARY_PATH=/toolkit/lib64",
                "--user",
                f"{os.getuid()}:{os.getgid()}",
                "--ulimit",
                "memlock=-1",
                "--publish",
                f"{config.host}:{config.port}:8080",
                "--log-opt",
                "max-size=20m",
                "--log-opt",
                "max-file=3",
                "--mount",
                f"type=bind,src={config.runtime_directory},dst=/runtime,readonly",
                "--mount",
                f"type=bind,src={Path(config.model_path).parent},dst=/models,readonly",
                "--mount",
                f"type=bind,src={config.toolkit_directory},dst=/toolkit,readonly",
                config.image_id,
                *config.command(),
            )
            self.provenance = "workbench_created"
            self.verify()
            # Durable container ID precedes GPU start, including daemon timeout.
            if on_identity:
                on_identity(self.identity())
            try:
                docker("start", self.cid)
            except Exception as exc:
                raise ServerStartupTimeout(
                    "Docker start outcome unknown; identity retained"
                ) from exc
            self.generation = self.verify()["State"]["StartedAt"]
            self.pid_generation = container_process(self.verify()["State"]["Pid"], config.command())
            if on_identity:
                on_identity(self.identity())
        deadline = time.monotonic() + kwargs.get("wait_seconds", config.startup_timeout_seconds)
        backend = self.backend(kwargs.get("timeout_seconds", 3600))
        while time.monotonic() < deadline:
            if not self.verify()["State"]["Running"]:
                raise ServerLaunchError("NInfer exited during startup; reconcile exact container")
            try:
                r = backend._session.get(
                    backend.server_url + "/health", timeout=3, headers=backend._headers(),
                    allow_redirects=False,
                )
                if r.ok and r.json().get("status") == "ok":
                    return backend
            except (requests.RequestException, ValueError):
                pass
            time.sleep(0.25)
        raise ServerStartupTimeout("NInfer readiness timeout; container and GPU lease retained")

    def begin_request(self, owner):
        if owner != self.owner or not self.verify()["State"]["Running"]:
            raise ServerLaunchError("NInfer execution lease mismatch")
        self.idle()
        self.active += 1

    def end_request(self, owner):
        if owner != self.owner or self.active != 1:
            raise ServerLaunchError("NInfer execution lease mismatch")
        self.active -= 1

    def stop(self, lease_owner):
        if self.owner != lease_owner or self.active or not self.cid:
            raise ServerLaunchError("Cannot stop foreign or active NInfer lease")
        c = self.verify(allow_missing=True)
        if c is not None and self.generation is None:
            raise ServerLaunchError("NInfer startup generation is unconfirmed")
        if c is not None and c["State"]["Running"]:
            self.idle()
            self.verify()
            docker("stop", "--time", "60", self.cid)
        if not container_dead({"container_id": self.cid, "startup_pending": self.generation is None}):
            raise ServerLaunchError("Container stop unconfirmed; lease retained")
        gpu_clear()
        # Never remove an administrator-adopted container or its data.
        if self.provenance == "workbench_created" and self.verify(allow_missing=True) is not None:
            docker("rm", self.cid)
        self.__init__()
        return True

    def acknowledge_dead(self, owner):
        if self.owner != owner or not container_dead(
            {
                "container_id": self.cid,
                "startup_pending": self.generation is None,
            }
        ):
            raise ServerLaunchError("Cannot acknowledge live/foreign container")
        self.active = 0
        self.cid = self.config = self.generation = self.owner = None
        self.pid_generation = None

    def status(self):
        if not self.cid:
            return {"pid": None, "running": False, "engine": "ninfer"}
        c = self.verify()
        return {
            "pid": c["State"]["Pid"],
            "running": c["State"]["Running"],
            "engine": "ninfer",
            "instance": self.identity(),
            "active_requests": self.active,
        }


class EngineManager:
    """Keep the scheduler independent of launch arguments and ownership mechanisms."""

    def __init__(self, llama):
        self.llama = llama
        self.ninfer = NInferDocker()
        from .strata import StrataService
        self.strata = StrataService()
        self.script = GenericScriptService()
        self.external = ExternalService()
        self.current = llama
        self.config = None

        self.coordinate_gpu = False
        self._runtime_observation = None

    def refresh_runtime(self, identity):
        """Refresh manager-backed identities away from request and queue threads."""
        from .strata import strata_observation

        if not identity:
            return
        kind = identity.get("kind")
        if kind == "docker":
            state = container_observation(identity)
        elif kind == "strata":
            state = strata_observation(identity)
        else:
            return
        self._runtime_observation = (identity, state, time.monotonic())

    def runtime_observation(self, identity):
        """Return the recorded instance's state without waiting on an adapter."""
        if not identity:
            return "unknown"
        kind = identity.get("kind")
        if kind == "script":
            return process_observation(identity)
        if kind in {"docker", "strata"}:
            pid_generation = identity.get("pid_generation")
            if pid_generation and process_observation(pid_generation) == "stopped":
                return "stopped"
            sample = self._runtime_observation
            if sample and sample[0] == identity and time.monotonic() - sample[2] <= 10:
                return sample[1]
            return "unknown"
        state = process_observation(identity)
        if state != "unknown" or identity.get("start_ticks"):
            return state
        # On Windows, the original child handle remains authoritative. This
        # fallback cannot observe a process from a former worker.
        child = getattr(self.llama, "_process", None)
        if (
            self.current is self.llama and child is not None and child.pid == identity.get("pid")
            and identity.get("instance_token")
            and identity["instance_token"] == getattr(self.llama, "_instance_token", None)
        ):
            return "running" if child.poll() is None else "stopped"
        return "unknown"

    def coordinated(self):
        return self.coordinate_gpu or bool(getattr(self.config, "switch_lock", ""))

    def llama_idle(self, lease_owner):
        if self.current is not self.llama or not self.coordinated():
            return
        status = self.llama.status()
        if not status.get("pid") or status.get("running") is False:
            return
        if status.get("lease_owner", lease_owner) != lease_owner:
            raise ServerLaunchError("Cannot inspect the endpoint of a foreign llama.cpp lease")
        backend = ServerBackend(
            server_url=self.llama._endpoint(self.config),
            api_key_env=getattr(self.config, "api_key_env", ""),
        )
        try:
            if sys.platform.startswith("linux") and hasattr(self.llama, "_process"):
                from .services import owns_listener

                url = urlsplit(backend.server_url)
                if owns_listener(status["pid"], url.hostname, url.port) is not True:
                    raise ServerLaunchError("llama.cpp listening socket ownership is unconfirmed")
            response = backend._session.get(
                backend.server_url + "/slots", timeout=10, allow_redirects=False,
            )
            response.raise_for_status()
            slots = response.json()
            if not isinstance(slots, list) or not slots or any(
                not isinstance(slot, dict) or slot.get("is_processing") is not False
                for slot in slots
            ):
                raise ServerLaunchError("llama.cpp slots busy or idle state unconfirmed")
        except Exception as exc:
            raise ServerLaunchError("Cannot confirm llama.cpp idle state") from exc
        finally:
            backend._session.close()

    def begin_request(self, lease_owner):
        self.llama_idle(lease_owner)
        return self.current.begin_request(lease_owner)

    @staticmethod
    def prepare(config):
        from .strata import StrataProfile
        if isinstance(config, (NInferProfile, StrataProfile, ServiceProfile)):
            return config
        alias = getattr(config, "model_alias", "")
        return replace(
            config,
            extra_args=config.extra_args
            + " --no-context-shift --parallel 1"
            + (" --alias " + alias if alias else ""),
        )

    def adapter(self, config):
        from .strata import StrataProfile
        if isinstance(config, StrataProfile):
            return self.strata
        if isinstance(config, ServiceProfile):
            return self.script if config.managed else self.external
        return self.ninfer if isinstance(config, NInferProfile) else self.llama

    def is_running_for(self, config):
        return self.current is self.adapter(config) and self.current.is_running_for(config)

    def start(self, config, **kwargs):
        if isinstance(config, ServiceProfile) and not config.managed:
            raise ServerLaunchError("An external service has no managed lifecycle")
        self.current = self.adapter(config)
        self.config = config
        if self.current is self.script and self.coordinated() and not self.current.is_running_for(config):
            gpu_clear()
        if self.current is self.llama:
            kwargs.pop("on_identity", None)
            if self.coordinated() and not self.current.is_running_for(config):
                gpu_clear()
            for field, path in (
                ("model_sha256", config.model_path),
                ("binary_sha256", config.binary_path),
                ("mmproj_sha256", config.mmproj_path),
            ):
                expected = getattr(config, field, "")
                if expected and digest_file(path) != expected:
                    raise ServerLaunchError(f"{field} mismatch")
        backend = self.current.start(config, **kwargs)
        if isinstance(backend, ServerBackend):
            backend.strict_transport = True
            backend.api_key_env = getattr(config, "api_key_env", "")
            backend._session.headers.update(backend._headers())
        return backend

    def stop(self, lease_owner):
        self.llama_idle(lease_owner)
        result = self.current.stop(lease_owner=lease_owner)
        if self.coordinated() and self.current in (self.llama, self.script):
            gpu_clear()
        return result

    def identity(self, process_identity, boot_id):
        if self.current is not self.llama:
            identity = self.current.identity()
            # The launch adapter has just verified the current manager identity.
            if identity.get("kind") in {"docker", "strata"} and (
                identity.get("pid") and not identity.get("startup_pending")
            ):
                self._runtime_observation = (identity, "running", time.monotonic())
            return identity
        pid = self.current.status()["pid"]
        identity = process_identity(pid) or {"pid": pid, "boot_id": boot_id()}
        token = getattr(self.current, "_instance_token", None)
        if token:
            identity["instance_token"] = token
        return identity

    def snapshot(self, profile, identity, config=None):
        config = self.config if config is None else config
        if isinstance(config, ServiceProfile):
            return {
                "engine": config.engine, "profile": profile, "config_fingerprint": fingerprint(config),
                "logical_context": config.context_size, "weight_identity": {"model_alias": config.model_alias},
                "binary_identity": {"sha256": None}, "instance": identity, "source": "runtime_probe",
            }
        return {
            "engine": getattr(config, "engine", "llama.cpp"),
            "profile": profile,
            "config_fingerprint": fingerprint(config),
            "logical_context": config.context_size,
            "weight_identity": {
                "filename": Path(config.model_path).name,
                "sha256": getattr(config, "model_sha256", None) or None,
            } if getattr(config, "engine", "llama.cpp") != "strata" else {
                "model_alias": config.model_alias, "sha256": None,
                "manifest_filename": Path(config.config_path).name,
                "manifest_sha256": config.config_sha256,
            },
            "binary_identity": {"sha256": getattr(config, "binary_sha256", None) or None},
            "instance": identity,
            "source": "runtime_probe",
        }

    def no_instance_created(self, lease_owner=None):
        # Docker create never starts CUDA work. start is issued only after the
        # full returned ID is bound and durably reported. Unrecorded starts are
        # still quarantined across worker restart, not inferred from this flag.
        if self.current is self.ninfer:
            return self.ninfer.cid is None
        if self.current is self.strata:
            return self.strata.unit is None
        if self.current is self.llama:
            state = self.llama.status()
            return (
                state.get("pid") is None
                or state.get("running") is False
                or (lease_owner is not None and state.get("lease_owner", lease_owner) != lease_owner)
            )
        return self.current.status().get("pid") is None

    def __getattr__(self, name):
        return getattr(self.current, name)
