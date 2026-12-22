from types import SimpleNamespace

import json

import pytest

from scripts.verify_workbench_runtime import Acceptance, CheckFailed, fresh_image_graph


def test_runtime_acceptance_matrix_with_offline_responses(tmp_path, monkeypatch):
    profile_engines = {"short": "strata", "n": "ninfer", "l": "llama.cpp",
                       "long": "strata", "external": "external"}
    matrix = [(profile, engine) for profile, engine in profile_engines.items()]
    profiles = [{"id": profile, "engine": engine, "managed": engine != "external"}
                for profile, engine in matrix]
    runner = Acceptance(SimpleNamespace(
        output=tmp_path / "result.json", timeout=3, sample_local_gpu=False,
        strata_short="short", strata_long="long", ninfer="n", llama="l",
        lifecycle_only=False, external_profile="external", long_input_tokens=None,
    ), "inference-secret", "admin-secret")
    jobs = {}
    operations = {}
    pending_operations = {}
    resident = None
    instance = None
    text_order = []
    operation_order = []

    def set_resident(profile):
        nonlocal resident, instance
        if resident != profile:
            resident = profile
            instance = f"{profile}:{len(jobs)}:{len(operations)}" if profile else None

    def api(method, path, body=None, *, role="ordinary", codes=(200,), decode=True):
        if path.endswith("/status"):
            return {"worker_pid": 10, "gpu": {"blocked": False},
                    "runtime": {"resident_profile": resident, "instance_id": instance}}
        if path == "/queue":
            return {"queue_running": [], "queue_pending": []}
        if path == "/lwb/v1/profiles":
            return {"profiles": profiles}
        if path.startswith("/lwb/v1/operations/"):
            key = path.rsplit("/", 1)[1]
            record = operations[key]
            if record["state"] == "queued":
                profile, action, old_instance = pending_operations.pop(key)
                if action == "load":
                    set_resident(profile)
                    record.update(state="ready", result={"instance_id": instance})
                else:
                    released = old_instance == instance
                    record.update(state="completed", result={"released": released})
                    if released:
                        set_resident(None)
            return record.copy()
        if path.startswith("/lwb/v1/profiles/"):
            profile, action = path.split("/")[-2:]
            if not decode:
                return 403 if role == "ordinary" else 409
            assert role == "admin"
            key = body["request_id"]
            if key in operations:
                return operations[key]
            operation_order.append((profile, action))
            if any(job["state"] == "running" for job in jobs.values()):
                pending_operations[key] = (profile, action, instance)
                state, result = "queued", {}
            elif action == "load":
                set_resident(profile)
                state, result = "ready", {"instance_id": instance}
            else:
                state, result = "completed", {"released": bool(resident)}
                set_resident(None)
            record = {"operation_id": key, "state": state, "result": result,
                      "created_at": 1, "updated_at": 2}
            operations[key] = record
            return record
        if path == "/lwb/v1/requests":
            item = {"state": "queued", **body}
            jobs[body["request_id"]] = item
            return item.copy()
        if path.startswith("/lwb/v1/requests/"):
            request_id = path.split("/")[4]
            job = jobs[request_id]
            if path.endswith("/cancel"):
                job["state"] = "cancelled"
            elif job["payload"]["max_tokens"] == 1024 and job["state"] == "queued":
                job["state"] = "running"
            elif job["state"] != "cancelled":
                set_resident(job["profile"])
                text_order.append(job["profile"])
                job.update(state="completed", response={"choices": [
                    {"message": {"content": '{"status":"READY"}'}},
                ], "usage": {"prompt_tokens": 10}}, model={"input_tokens": 10, "n_ctx": 4096})
            return job.copy()
        if path == "/prompt":
            text_order.append("image")
            set_resident(None)
            return {"prompt_id": body["prompt_id"]}
        if path.startswith("/history/"):
            return {path.rsplit("/", 1)[1]: {
                "status": {"completed": True, "status_str": "success"},
                "outputs": {"1": {"images": [{"filename": "not-in-report.png"}]}},
            }}
        pytest.fail(f"Unexpected {method} {path}")

    monkeypatch.setattr(runner, "api", api)
    monkeypatch.setattr("scripts.verify_workbench_runtime.time.sleep", lambda _: None)
    runner.run({"1": {"class_type": "SaveImage"}})
    runner.save()
    runner.session.close()
    assert text_order[-6:] == ["short", "n", "l", "long", "image", "short"]
    assert operation_order[-1] == ("short", "unload") and resident is None
    report = runner.args.output.read_text()
    assert json.loads(report)["passed"] is True
    assert "-secret" not in report and "not-in-report.png" not in report
    assert runner.args.output.stat().st_mode & 0o777 == 0o600


def test_image_acceptance_reseeds_literal_sampler_inputs():
    graph = {"1": {"class_type": "KSampler", "inputs": {"seed": 42}}}
    assert fresh_image_graph(graph, None, None)["1"]["inputs"]["seed"] != 42
    with pytest.raises(CheckFailed, match="literal sampler seed"):
        fresh_image_graph({"1": {"class_type": "KSampler", "inputs": {"seed": ["2", 0]}}}, None, None)
