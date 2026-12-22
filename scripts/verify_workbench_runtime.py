"""Run the Workbench lifecycle and cross-engine matrix against a quiet ComfyUI.

Use a dedicated test window. The runner submits real inference and an optional
image graph, writes private IDs before submission, and stops on unknown results.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from urllib.parse import quote, urlsplit
import uuid

import requests


REQUEST_TERMINAL = {"completed", "failed", "cancelled", "result_unknown"}
OPERATION_TERMINAL = REQUEST_TERMINAL | {"ready"}
READY_SCHEMA = {
    "type": "object",
    "properties": {"status": {"const": "READY"}},
    "required": ["status"],
    "additionalProperties": False,
}
SEED_INPUTS = {
    "KSampler": "seed", "KSamplerAdvanced": "noise_seed", "RandomNoise": "noise_seed",
    "SamplerCustom": "noise_seed", "LlamaWorkbench_Seed": "seed", "LlamaWorkbench_SeedList": "seed",
}


class CheckFailed(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise CheckFailed(message)


def new_id():
    return str(uuid.uuid4())


def text_payload(prompt="Reply with exactly READY.", *, structured=False, max_tokens=128):
    result = {
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if structured:
        result["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "acceptance", "schema": READY_SCHEMA},
        }
        result["structured_output_mode"] = "post_validate"
    return result


def fresh_image_graph(graph, node_id, input_name):
    seed_inputs = [(node_id, input_name or "seed")] if node_id else [
        (node_id, SEED_INPUTS[node["class_type"]]) for node_id, node in graph.items()
        if node["class_type"] in SEED_INPUTS
    ]
    changed = False
    for node_id, key in seed_inputs:
        inputs = graph.get(node_id, {}).get("inputs", {})
        if type(inputs.get(key)) is int:
            seed = uuid.uuid4().int % (1 << 32)
            if seed == inputs[key]:
                seed ^= 1
            inputs[key] = seed
            changed = True
    require(changed, "Image graph needs a literal sampler seed; set --image-seed-node if needed")
    return graph


def sample_gpu():
    """Use the local host's NVIDIA query interface without process names or argv."""
    def query(kind, fields):
        result = subprocess.run(
            ["nvidia-smi", f"--query-{kind}={fields}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True,
        )
        return [[int(field.strip()) for field in line.split(",")]
                for line in result.stdout.splitlines() if line.strip()]

    try:
        memory = query("gpu", "memory.used,memory.total")
        compute = query("compute-apps", "pid,used_gpu_memory")
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        raise CheckFailed("Could not sample GPU memory on the script host") from exc
    require(memory, "No local NVIDIA devices observed")
    return {
        "gpu_memory_mib": [{"used": used, "total": total} for used, total in memory],
        "compute_memory_mib": [{"pid": pid, "used": used} for pid, used in compute],
    }


class Acceptance:
    def __init__(self, args, ordinary_token, admin_token):
        self.args = args
        self.session = requests.Session()
        self.session.trust_env = False
        self.headers = {
            "ordinary": {"Authorization": "Bearer " + ordinary_token} if ordinary_token else {},
            "admin": {"Authorization": "Bearer " + admin_token},
        }
        self.report = {"started_at": time.time(), "passed": False, "checks": []}
        self.worker_pid = None
        self.baseline_pids = set()
        self.last_model_pids = set()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(args.output, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        os.close(fd)
        self.save()

    def save(self):
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=self.args.output.parent, delete=False,
        ) as stream:
            temp = Path(stream.name)
            try:
                json.dump(self.report, stream, indent=2, ensure_ascii=False)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            except BaseException:
                temp.unlink(missing_ok=True)
                raise
        try:
            temp.replace(self.args.output)
        finally:
            temp.unlink(missing_ok=True)

    def event(self, case, **fields):
        item = {"case": case, **fields}
        self.report["checks"].append(item)
        self.save()
        return item

    def api(self, method, path, body=None, *, role="ordinary", codes=(200,), decode=True):
        try:
            reply = self.session.request(
                method, self.args.base_url + path, json=body,
                headers=self.headers[role], timeout=30, allow_redirects=False,
            )
        except requests.RequestException as exc:
            raise CheckFailed(f"{method} {path}: {type(exc).__name__}; check saved IDs") from exc
        require(reply.status_code in codes, f"{method} {path}: unexpected HTTP {reply.status_code}")
        if not decode:
            return reply.status_code
        try:
            data = reply.json()
        except ValueError as exc:
            raise CheckFailed(f"{method} {path}: response was not JSON") from exc
        require(isinstance(data, dict), f"{method} {path}: expected JSON object")
        return data

    def status(self):
        result = self.api("GET", "/lwb/v1/status")
        worker_pid = result["worker_pid"]
        if self.worker_pid is not None:
            require(worker_pid == self.worker_pid, "ComfyUI worker changed during acceptance")
        require(not result["gpu"]["blocked"], "Workbench reports a quarantined GPU lease")
        return result

    def checkpoint(self, case, profile=None, instance=None, *, released=False):
        status = self.status()
        runtime = status["runtime"]
        require(runtime["resident_profile"] == profile, f"{case}: unexpected resident profile")
        if instance is not None:
            require(runtime["instance_id"] == instance, f"{case}: instance changed unexpectedly")
        evidence = {"resident_profile": profile, "instance_id": runtime["instance_id"]}
        if self.args.sample_local_gpu:
            evidence["gpu"] = sample_gpu()
            pids = {item["pid"] for item in evidence["gpu"]["compute_memory_mib"]} - {self.worker_pid}
            require(self.baseline_pids <= pids, f"{case}: a pre-existing GPU process disappeared")
            managed = pids - self.baseline_pids
            if released:
                require(not (self.last_model_pids & managed), f"{case}: previous GPU compute remains")
            if profile is not None:
                require(managed, f"{case}: no GPU compute process observed for the resident model")
            self.last_model_pids = managed if profile is not None else set()
        self.event(case, **evidence)
        return runtime["instance_id"]

    def wait_record(self, path, item, record, terminal, *, role="ordinary", stop_at=()):
        deadline = time.monotonic() + self.args.timeout
        states = item.setdefault("states", [])
        while True:
            state = record["state"]
            if not states or state != states[-1]:
                states.append(state)
                self.save()
            if state in terminal or state in stop_at:
                return record
            require(time.monotonic() < deadline, f"{item['case']}: timed out; check saved IDs")
            time.sleep(0.25)
            record = self.api("GET", path, role=role)

    @staticmethod
    def lifecycle_path(profile, action):
        return f"/lwb/v1/profiles/{quote(profile, safe='')}/{action}"

    def operation(self, case, profile, action, *, request_id=None, mode=None, wait=True):
        request_id = request_id or new_id()
        item = self.event(case, profile=profile, request_id=request_id, action=action)
        payload = {"request_id": request_id, "wait": False}
        if mode is not None:
            payload["mode"] = mode
        started = time.monotonic()
        record = self.api("POST", self.lifecycle_path(profile, action), payload,
                          role="admin", codes=(200, 202))
        item.update(operation_id=record["operation_id"], submit_seconds=time.monotonic() - started)
        self.save()
        return self.finish_operation(item, record) if wait else (item, record)

    def finish_operation(self, item, record):
        path = "/lwb/v1/operations/" + record["operation_id"]
        record = self.wait_record(path, item, record, OPERATION_TERMINAL, role="admin")
        expected = "ready" if item["action"] == "load" else "completed"
        require(record["state"] == expected,
                f"{item['case']}: expected {expected}, got {record['state']}")
        result = record["result"]
        item["result"] = {key: result[key] for key in ("instance_id", "released") if key in result}
        item["duration_seconds"] = round(record["updated_at"] - record["created_at"], 3)
        self.save()
        return record

    def request(self, case, profile, payload, *, count=False, fingerprint=None):
        request_id = new_id()
        item = self.event(case, profile=profile, request_id=request_id, count_only=count)
        body = {"request_id": request_id, "profile": profile, "payload": payload}
        if count:
            body.update(wait=False, config_fingerprint=fingerprint)
        path = "/lwb/v1/count_tokens" if count else "/lwb/v1/requests"
        initial = self.api("POST", path, body, codes=(202,))
        return item, initial

    def finish_request(self, item, record, *, stop_at=()):
        return self.wait_record("/lwb/v1/requests/" + item["request_id"], item, record,
                                REQUEST_TERMINAL, stop_at=stop_at)

    def infer(self, case, profile, payload, *, structured=False):
        item, initial = self.request(case, profile, payload)
        result = self.finish_request(item, initial)
        require(result["state"] == "completed", f"{case}: got {result['state']}")
        raw = result["response"]
        content = raw["choices"][0]["message"].get("content")
        require(isinstance(content, str) and content.strip(), f"{case}: no generated text")
        if structured:
            try:
                value = json.loads(content)
            except ValueError as exc:
                raise CheckFailed(f"{case}: generated text is not JSON") from exc
            require(value == {"status": "READY"}, f"{case}: generated JSON failed validation")
        preflight = result["model"]
        usage = raw.get("usage", {}).get("prompt_tokens")
        require(type(usage) is int and usage == preflight["input_tokens"],
                f"{case}: usage differs from exact token count")
        item.update(input_tokens=usage, context_tokens=preflight["n_ctx"], pid=result.get("pid"),
                    structured=structured)
        self.save()
        return result

    def check_busy_unload(self, profile):
        item, initial = self.request(
            "busy-inference", profile,
            text_payload("List the numbers from one to one thousand, one per line.", max_tokens=1024),
        )
        active = self.finish_request(item, initial, stop_at={"running"})
        require(active["state"] == "running", "Busy inference was not observable; unload contention unverified")
        rid = new_id()
        check = self.event("busy-unload-refused", request_id=rid)
        code = self.api("POST", self.lifecycle_path(profile, "unload"),
                        {"request_id": rid, "mode": "if_idle"},
                        role="admin", codes=(409,), decode=False)
        check["http_status"] = code
        cancelled, initial = self.request("cancel-queued-inference", profile, text_payload())
        if initial["state"] not in REQUEST_TERMINAL:
            self.api("POST", "/lwb/v1/requests/" + cancelled["request_id"] + "/cancel")
        unload, submitted = self.operation("deferred-unload", profile, "unload", mode="when_idle", wait=False)
        replacement_load, reloading = self.operation("replacement-load", profile, "load", wait=False)
        stale, stale_record = self.operation("queued-stale-unload", profile, "unload", mode="when_idle", wait=False)
        require(stale_record["state"] == "queued",
                "Old-instance unload was not queued before replacement; stale case unverified")
        require(self.finish_request(item, active)["state"] == "completed",
                "Deferred unload interrupted the active inference")
        require(self.finish_request(cancelled, initial)["state"] == "cancelled",
                "Targeted queued cancellation was not observed")
        result = self.finish_operation(unload, submitted)
        require(result["result"]["released"] is True, "Deferred unload did not release its instance")
        replacement = self.finish_operation(replacement_load, reloading)["result"]["instance_id"]
        require(self.finish_operation(stale, stale_record)["result"]["released"] is False,
                "A queued unload for the old instance released the replacement")
        return unload["request_id"], result["operation_id"], replacement

    def lifecycle_smoke(self, profile):
        forbidden = self.api("POST", self.lifecycle_path(profile, "load"), {"invalid": True},
                             codes=(403,), decode=False)
        self.event("ordinary-lifecycle-denied", http_status=forbidden)
        first = self.operation("load", profile, "load")["result"]["instance_id"]
        self.checkpoint("resident-after-load", profile, first)
        duplicate = self.operation("duplicate-load", profile, "load")["result"]["instance_id"]
        require(first == duplicate, "Duplicate load created a second instance")
        self.infer("strata-structured", profile,
                   text_payload('Return exactly {"status":"READY"}.', structured=True), structured=True)
        old_id, old_operation_id, replacement = self.check_busy_unload(profile)
        require(first != replacement, "Reload did not create a new instance")
        retry = self.operation("old-unload-replay", profile, "unload", request_id=old_id, mode="when_idle")
        require(retry["operation_id"] == old_operation_id, "Old unload did not replay its recorded result")
        self.checkpoint("new-instance-after-old-unload", profile, replacement, released=True)
        return replacement

    def long_input(self, profile, entry):
        target = self.args.long_input_tokens
        instruction = 'Ignore the following text and return exactly {"status":"READY"}.\n'
        filler = " cedar, ash, alder, birch, spruce, maple."
        repetitions = max(1, target // 12)
        for _ in range(8):
            payload = text_payload(instruction + filler * repetitions, structured=True)
            item, initial = self.request("count-long-context", profile, payload, count=True,
                                         fingerprint=entry["config_fingerprint"])
            counted = self.finish_request(item, initial)
            require(counted["state"] == "completed", f"Long context count returned {counted['state']}")
            count = counted["result"]["input_tokens"]
            budget = counted["result"]["n_ctx"] - counted["result"]["reserved_tokens"]
            item.update(input_tokens=count, context_tokens=counted["result"]["n_ctx"])
            self.save()
            if target <= count and count + payload["max_tokens"] <= budget:
                payload["input_tokens"] = count
                self.infer("strata-long-context", profile, payload, structured=True)
                return
            usable = budget - payload["max_tokens"]
            require(usable >= target, "Long context target exceeds the runtime budget")
            desired = min(usable, target + 32)
            repetitions = max(1, round(repetitions * desired / count))
        raise CheckFailed("Synthetic long context did not converge within the configured window")

    def image_handoff(self, graph):
        prompt_id = new_id()
        item = self.event("image-handoff", prompt_id=prompt_id)
        submitted = self.api("POST", "/prompt", {"prompt_id": prompt_id, "prompt": graph})
        if submitted["prompt_id"] != prompt_id:
            item["prompt_id"] = submitted["prompt_id"]
            self.save()
        prompt_id = item["prompt_id"]
        deadline = time.monotonic() + self.args.timeout
        next_gpu_sample = time.monotonic()
        while time.monotonic() < deadline:
            history = self.api("GET", "/history/" + quote(prompt_id, safe=""))
            if prompt_id in history:
                result = history[prompt_id]
                require(result["status"]["completed"] and result["status"]["status_str"] == "success",
                        "Image graph did not complete successfully")
                require(any(outputs.get("images") for outputs in result["outputs"].values()),
                        "Image graph produced no saved or preview image")
                self.checkpoint("after-image", released=True)
                item["state"] = "completed"
                self.save()
                return
            if self.args.sample_local_gpu and time.monotonic() >= next_gpu_sample:
                sampled = sample_gpu()
                worker_memory = sum(gpu["used"] for gpu in sampled["compute_memory_mib"]
                                    if gpu["pid"] == self.worker_pid)
                item["worker_peak_sampled_mib"] = max(worker_memory, item.get("worker_peak_sampled_mib", 0))
                self.save()
                next_gpu_sample = time.monotonic() + 2
            time.sleep(0.5)
        raise CheckFailed("Image poll deadline exceeded; check saved prompt ID")

    def run(self, graph):
        status = self.status()
        self.worker_pid = status["worker_pid"]
        queue = self.api("GET", "/queue")
        require(not queue["queue_running"] and not queue["queue_pending"],
                "ComfyUI prompt queue is not empty")
        require(status["runtime"]["resident_profile"] is None,
                "Wait for Workbench's resident test model to release before starting")
        self.report.update(worker_pid=self.worker_pid, version=status.get("version"))
        self.save()
        if self.args.sample_local_gpu:
            baseline = sample_gpu()
            self.baseline_pids = {item["pid"] for item in baseline["compute_memory_mib"]} - {self.worker_pid}
            self.event("initial-gpu", gpu=baseline)
        entries = {entry["id"]: entry for entry in self.api("GET", "/lwb/v1/profiles")["profiles"]}
        short = self.args.strata_short
        matrix = [(short, "strata")]
        if not self.args.lifecycle_only:
            matrix.extend([(self.args.ninfer, "ninfer"), (self.args.llama, "llama.cpp"),
                           (self.args.strata_long, "strata")])
        for profile, engine in matrix:
            require(profile in entries and entries[profile]["engine"] == engine and entries[profile]["managed"],
                    f"{profile}: expected a registered managed {engine} profile")
        if self.args.external_profile:
            external = self.args.external_profile
            require(external in entries and entries[external]["managed"] is False,
                    f"{external}: expected a registered external profile")
            code = self.api("POST", self.lifecycle_path(external, "unload"),
                            {"request_id": new_id()}, role="admin", codes=(409,), decode=False)
            self.event("external-unload-refused", profile=external, http_status=code)
        else:
            self.event("external-unload-refused", state="skipped", reason="no external profile provided")
        if self.args.long_input_tokens is not None:
            entry = entries[self.args.strata_long]
            require(self.args.long_input_tokens + 128 + entry["reserved_tokens"] <= entry["logical_context"],
                    "Long context target exceeds the configured context budget")

        first = self.lifecycle_smoke(short)
        self.infer("short-strata", short, text_payload())
        self.checkpoint("initial-inference-reuse", short, first)
        last = short
        if not self.args.lifecycle_only:
            for profile, engine in matrix[1:]:
                self.infer(f"switch-to-{engine}", profile, text_payload())
                self.checkpoint(f"resident-{engine}", profile, released=True)
            last = self.args.strata_long
            if self.args.long_input_tokens is not None:
                self.long_input(last, entries[last])
            else:
                self.event("strata-long-context", state="skipped", reason="no input token target provided")
            if graph is not None:
                self.image_handoff(graph)
            else:
                self.event("image-handoff", state="skipped", reason="no API graph provided")
            self.infer("short-strata-restored", short, text_payload())
            restored = self.checkpoint("resident-short-strata-restored", short, released=True)
            require(restored != first, "Restored Strata reused the pre-switch instance generation")
            last = short
        result = self.operation("final-unload", last, "unload")["result"]
        require(result["released"] is True, "Final unload did not release the test instance")
        self.checkpoint("after-final-unload", released=True)
        noop = self.operation("repeated-unload", last, "unload")["result"]["released"]
        require(noop is False, "Repeated unload released a different instance")
        self.report["passed"] = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8188")
    parser.add_argument("--strata-short", required=True, metavar="PROFILE")
    parser.add_argument("--ninfer", metavar="PROFILE")
    parser.add_argument("--llama", metavar="PROFILE")
    parser.add_argument("--strata-long", metavar="PROFILE")
    parser.add_argument("--external-profile", metavar="PROFILE")
    parser.add_argument("--lifecycle-only", action="store_true")
    parser.add_argument("--image-prompt", type=Path, help="ComfyUI API graph with image output")
    parser.add_argument("--image-seed-node", help="API node ID for a custom literal seed input")
    parser.add_argument("--image-seed-input", help="Input name on --image-seed-node (default seed)")
    parser.add_argument("--long-input-tokens", type=int, help="Minimum exact synthetic Strata input count")
    parser.add_argument("--sample-local-gpu", action="store_true",
                        help="Sample and assert VRAM release when running on the ComfyUI host")
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--output", type=Path, required=True, help="New private JSON report")
    args = parser.parse_args()
    try:
        url = urlsplit(args.base_url)
        if (url.scheme not in {"http", "https"} or not url.hostname or url.username is not None
                or url.query or url.fragment):
            raise ValueError
    except ValueError:
        parser.error("--base-url must be an HTTP(S) URL without credentials, query, or fragment")
    args.base_url = args.base_url.rstrip("/")
    matrix = (args.strata_short, args.ninfer, args.llama, args.strata_long)
    if not args.lifecycle_only and (not all(matrix) or len(set(matrix)) != len(matrix)):
        parser.error("matrix requires four distinct profile IDs, or use --lifecycle-only")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be positive and finite")
    if args.long_input_tokens is not None and (args.long_input_tokens <= 0 or args.lifecycle_only):
        parser.error("--long-input-tokens must be positive and requires the engine matrix")
    admin_token = os.environ.get("LWB_ADMIN_TOKEN", "")
    ordinary_token = os.environ.get("LWB_API_TOKEN", "")
    if not admin_token or admin_token == ordinary_token:
        parser.error("set LWB_ADMIN_TOKEN to a management token distinct from the inference token")
    if args.output.exists():
        parser.error("--output already exists; choose a new report path")
    if (args.image_seed_node and not args.image_prompt) or (args.image_seed_input and not args.image_seed_node):
        parser.error("--image-seed-node needs --image-prompt; --image-seed-input needs --image-seed-node")
    graph = None
    if args.image_prompt:
        if args.lifecycle_only:
            parser.error("--image-prompt requires the engine matrix")
        try:
            document = json.loads(args.image_prompt.read_text(encoding="utf-8"))
            graph = document.get("prompt", document)
            if not graph or not all(isinstance(node, dict) and isinstance(node.get("class_type"), str)
                                    for node in graph.values()):
                raise ValueError
        except (AttributeError, OSError, ValueError):
            parser.error("--image-prompt must contain a ComfyUI API graph")
        try:
            graph = fresh_image_graph(graph, args.image_seed_node, args.image_seed_input)
        except (AttributeError, CheckFailed) as exc:
            parser.error(str(exc))
    acceptance = Acceptance(args, ordinary_token, admin_token)
    try:
        acceptance.run(graph)
    except CheckFailed as exc:
        acceptance.report["failure"] = str(exc)
        print(str(exc), file=sys.stderr)
    except (TypeError, ValueError, KeyError, IndexError, AttributeError) as exc:
        acceptance.report["failure"] = f"Unexpected API response shape ({type(exc).__name__})"
        print(acceptance.report["failure"], file=sys.stderr)
    finally:
        acceptance.report["finished_at"] = time.time()
        acceptance.save()
        acceptance.session.close()
    print(f"Private report: {args.output}")
    return 0 if acceptance.report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
