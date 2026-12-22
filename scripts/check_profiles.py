"""Validate administrator profiles without restarting ComfyUI or loading models."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lwb.catalog import capabilities  # noqa: E402
from lwb.engines import NInferProfile, digest_file  # noqa: E402
from lwb.process import OwnedServer, ServerLaunchError, check_listen_address, _resolve_binary  # noqa: E402
from lwb.scheduler import CapabilityError, Scheduler, load_profiles  # noqa: E402
from lwb.services import ExternalService, ServiceProfile, _pidfd_api, probe_model  # noqa: E402
from lwb.strata import StrataProfile  # noqa: E402


class CheckError(ValueError):
    """A diagnostic safe to print without request bodies or local paths."""


def check_build(profile):
    if isinstance(profile, ServiceProfile):
        if not profile.managed:
            return
        service = profile.service
        directory = Path(service.working_directory)
        if not directory.is_dir() or not os.access(directory, os.X_OK):
            raise CheckError("working_directory is not an accessible directory")
        for name in ("start_script", "stop_script"):
            script = getattr(service, name)
            if script and (not Path(script).is_file() or not os.access(script, os.X_OK)):
                raise CheckError(f"{name} is not an executable file")
        try:
            open_handle, _ = _pidfd_api()
            os.close(open_handle(os.getpid()))
        except (OSError, ServerLaunchError):
            raise CheckError("Linux pidfd support is unavailable") from None
    elif isinstance(profile, StrataProfile):
        profile.validate_artifacts()
    elif isinstance(profile, NInferProfile):
        if digest_file(Path(profile.runtime_directory) / "ninfer-serve") != profile.binary_sha256:
            raise CheckError("NInfer binary hash differs")
    else:
        binary = _resolve_binary(profile.binary_path)
        OwnedServer()._command_for(binary, profile)
        OwnedServer._probe(binary)
        OwnedServer._check_custom_options(binary, profile.extra_args)


def check_service_bind(profile):
    try:
        check_listen_address(profile.service.bind_host, profile.port)
        if profile.service.bind_host != profile.host:
            check_listen_address(profile.host, profile.port)
    except ServerLaunchError:
        raise CheckError("configured script bind address or port is unavailable") from None


def probe_service(profile):
    if profile.api_key_env and not os.environ.get(profile.api_key_env):
        raise CheckError("the configured API key environment variable is empty or unset")
    backend = ExternalService.backend(profile, timeout=3)
    with backend._session as session:
        try:
            health_path = profile.service.health_path
            if health_path and session.get(backend.server_url + health_path, timeout=3).status_code != 200:
                raise CheckError("the configured health endpoint did not return HTTP 200")
            try:
                _, context = probe_model(profile, backend)
            except ServerLaunchError:
                raise CheckError("model discovery failed; check endpoint access, alias and context") from None

            exact_count = profile.token_count_method == "apply_template"
            if exact_count:
                if context is None:
                    props = Scheduler._json(session, backend.server_url, "/props")
                    settings = props.get("default_generation_settings") if isinstance(props, dict) else None
                    context = settings.get("n_ctx") if isinstance(settings, dict) else None
                    if type(context) is not int or context != profile.context_size:
                        raise CheckError("/props did not confirm the configured context")
                messages = [{"role": "user", "content": "Token count check"}]
                template = Scheduler._json(session, backend.server_url, "/apply-template", {"messages": messages})
                prompt = template.get("prompt") if isinstance(template, dict) else None
                if not isinstance(prompt, str):
                    raise CheckError("/apply-template did not return a prompt string")
                result = Scheduler._json(session, backend.server_url, "/tokenize", {
                    "content": prompt, "add_special": True, "parse_special": True,
                })
                tokens = result.get("tokens") if isinstance(result, dict) else None
                if not isinstance(tokens, list) or any(type(token) is not int for token in tokens):
                    raise CheckError("/tokenize did not return an integer token array")
        except CapabilityError as exc:
            raise CheckError(f"{exc.detail['endpoint']} returned HTTP {exc.detail['status']}") from None
        except CheckError:
            raise
        except ValueError:
            raise CheckError("service returned malformed model or capability data") from None
        except requests.RequestException:
            raise CheckError("could not reach the configured service endpoint") from None
    return {"alias_verified": True, "observed_context": context, "exact_text_count_verified": exact_count}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profiles", type=Path)
    parser.add_argument(
        "--check-build",
        action="store_true",
        help="Check script paths and pidfd support, or verify existing engine artifacts/build flags",
    )
    parser.add_argument("--check-bind", action="store_true", help="Check local script bind addresses before launch")
    parser.add_argument(
        "--probe-service", metavar="PROFILE", action="append", default=[],
        help="Check an already-running script or external endpoint; repeat to probe multiple profiles",
    )
    args = parser.parse_args(argv)
    os.environ["LWB_PROFILES_FILE"] = str(args.profiles.resolve())
    try:
        profiles = load_profiles()
    except json.JSONDecodeError as exc:
        parser.exit(1, f"Invalid profile JSON at line {exc.lineno}, column {exc.colno}.\n")
    except OSError:
        parser.exit(1, "Could not read the profile configuration file.\n")
    except (TypeError, ValueError, AttributeError, OverflowError):
        parser.exit(1, "Profile configuration failed schema or scheduling policy validation.\n")

    probes = {}
    selected = set(args.probe_service)
    service_names = {name for name, profile in profiles.items() if isinstance(profile, ServiceProfile)}
    if selected - service_names:
        parser.error("--probe-service requires a registered script or external profile ID")
    for name, profile in profiles.items():
        try:
            if args.check_build:
                check_build(profile)
            if args.check_bind and isinstance(profile, ServiceProfile) and profile.managed:
                check_service_bind(profile)
            if name in selected:
                probes[name] = probe_service(profile)
        except CheckError as exc:
            parser.exit(1, f"Profile {name!r} validation failed: {exc}.\n")
        except (OSError, ServerLaunchError, ValueError) as exc:
            parser.exit(1, f"Profile {name!r} build verification failed ({type(exc).__name__}).\n")
    print(
        json.dumps(
            {
                "valid": True,
                "build_checked": args.check_build,
                "script_bind_checked": args.check_bind,
                "service_probes": probes,
                "profiles": {
                    name: {
                        "context_size": p.context_size,
                        "engine": p.engine,
                        "gpu_layers": getattr(p, "gpu_layers", None),
                        "mmproj_enabled": bool(getattr(p, "mmproj_path", "")),
                        "embedded_vision": isinstance(p, NInferProfile),
                        "startup_timeout_seconds": p.startup_timeout_seconds,
                        "capabilities": capabilities(p),
                    }
                    for name, p in profiles.items()
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
