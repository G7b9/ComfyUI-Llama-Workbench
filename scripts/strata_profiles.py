#!/usr/bin/env python3
"""Generate administrator profiles from the five reviewed local Strata configurations."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lwb.engines import digest_file  # noqa: E402
from lwb.strata import StrataProfile  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--python", required=True, type=Path)
    parser.add_argument("--switch-lock", required=True, type=Path)
    parser.add_argument("--port", type=int, default=18201)
    args = parser.parse_args()
    root = args.root.resolve()
    server = root / "source/terminal/serve/server.py"
    server_sha = digest_file(server)
    profiles = {}
    for name, filename in (
        ("strata-q4-256k", "strata-q4-k-xl.config.json"),
        ("strata-q4-1m", "strata-q4-k-xl-1m.config.json"),
        ("strata-q5-256k", "strata-q5-k-xl.config.json"),
        ("strata-iq4-256k", "strata-mtp.config.json"),
        ("strata-iq4-1m", "strata-iq4-1m.config.json"),
    ):
        path = root / filename
        config = json.loads(path.read_text())
        engine_args = config["args"]
        profile = dict(
            engine="strata",
            config_path=str(path),
            config_sha256=digest_file(path),
            python_path=str(args.python.resolve()),
            server_path=str(server),
            server_sha256=server_sha,
            binary_sha256=digest_file(config["exe"]),
            switch_lock=str(args.switch_lock.resolve()),
            model_alias=config["model_name"],
            context_size=int(engine_args[engine_args.index("--max-context") + 1]),
            port=args.port,
        )
        StrataProfile(**profile).validate_artifacts()
        profiles[name] = profile
    print(json.dumps(profiles, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
