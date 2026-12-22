# Managed Strata (v0.2.29 / CUDA engine 0.1.77)

Workbench uses the administrator's Strata JSON configuration and a dedicated
loopback port (18201 by default). The standalone service stays on its existing
50006 endpoint. The managed instance is started directly through a uniquely
named transient systemd user unit, with a per-instance access key and a shared
GPU flock. The systemd unit receives a duplicate of the Workbench flock's open
file description before executing the server, so it remains held if the worker
exits while the service is alive. Each operation verifies the runtime model,
context, and unit invocation identity.

## Deployment

1. Apply the compatibility patch to the pinned Strata v0.2.29 server source.
   The patch shares OpenAI prompt parsing, template arguments and schema
   injection with actual generation. Its text counting does not generate or
   load the model. For external vision encoders it uses the actual media-aware
   prompt preparation, and returns an explicit error for native readers without
   verified pre-inference image token counting.

   ```sh
   patch /opt/strata/source/terminal/serve/server.py scripts/strata-openai-count-tokens.patch
   ```

2. Generate the five administrator entries and merge them into the existing
   private profiles file, keeping the original default profile mapping.

   ```sh
   python scripts/strata_profiles.py --root /opt/strata --python /opt/python/bin/python \
     --switch-lock /private/deployment/model-switch.lock > /private/strata-profiles.json
   python scripts/check_profiles.py /private/strata-profiles.json --check-build
   ```

   The generator reads Q4 256K, Q4 1M, Q5 256K, IQ4 256K and IQ4 1M; the three
   256K configurations request 262400 tokens and the two 1M configurations
   request 1048576. The profile pins the JSON file, server script and engine
   binary SHA-256. Model artifacts referenced by the JSON must be maintained by
   the administrator. Revalidate and regenerate after any artifact update.

3. Update the installed Workbench runtime while ComfyUI is idle, then start or
   restart it using the existing deployment procedure. The new engine requires a
   functioning systemd user manager. The status endpoint exposes the installed
   profiles and capability declarations.

4. Clients can read the available model profiles, context limits and capabilities
   from `GET /lwb/v1/status` and select a configured `profile` when submitting
   each request. Use `/lwb/v1/count_tokens` to calculate the available output
   budget before submitting generation.

## API

`POST /lwb/v1/count_tokens` uses the same authorization, profile IDs and payload
format as `/lwb/v1/requests`. An optional caller-chosen `request_id` enables
status queries and cancellation through the existing request endpoints. The HTTP
operation waits for its queued counting job to reach a terminal state by default.
For background preparation, include `"wait": false` and a stable `request_id`.
The endpoint immediately returns HTTP 202 with the durable request record.
Query `/lwb/v1/requests/{request_id}` for results and GPU waiting information.
An optional `config_fingerprint` pins the expected profile configuration.
To cancel a previously submitted ID, use `/lwb/v1/requests/{request_id}/cancel`.
If the original count submission may have been lost, submit the same count
payload and request ID with `"wait": false, "cancel": true` to record cancellation
even before enqueueing. A worker restart preserves the request record and marks
unfinished requests `result_unknown`. When `/lwb/v1/status` reports
`gpu.blocked=false`, a client can safely retry counting with a new request ID.
Counts require no inference submission. Strata text counting starts the service
lazily when necessary. Other adapters may load the model to obtain exact counts.
Visual counting and any model loading execute in the same native queue.

```json
{"profile":"strata-q4-1m","request_id":"budget-1","payload":{"messages":[{"role":"user","content":"hello"}],"max_tokens":32,"chat_template_kwargs":{"enable_thinking":false}}}
```

The result contains `profile`, `model_id`, `n_ctx`, `input_tokens`,
`reserved_tokens`, `available_output_tokens`, token counting method and runtime
identity. Strata reserves eight tokens internally. Counting reports the remaining
budget even when the proposed output reservation would overflow; inference rejects
the overflow without reducing the reservation.

A native worker waiting for an external shared lock or external GPU occupancy
publishes `waiting_for_gpu` and the reason, wait time, and known compute PIDs.
The existing fair scheduler continues to admit jobs, and the waiting text job
can be cancelled by ID. `LWB_GPU_WAIT_SECONDS=0` is the unlimited default; a
positive finite value sets the external occupancy wait timeout.

Strata declares `constrained_decoding=false`. JSON Schema requests with mode
`enforce` fail explicitly. Requests using `post_validate` are prompted with the
schema and checked against the caller's original schema by Workbench. Strata
schema failures preserve a distinguishable structured-output error. Visual inputs
use the same bounded PNG/JPEG/WebP data-URI validation as NInfer.

## Verification and recovery

Use the existing queue acceptance scripts and `tests/test_strata.py`. In real
acceptance verify model identity, prompt count parity against generation usage,
logical context, process reuse, full stop, and GPU handoffs. A successful short
prompt in a 1M profile verifies the configured context, while a near-limit prompt
is required for a full-window capacity measurement.

The independently launched Strata service is an external occupant. An
administrator can explicitly authorize a one-time handoff of its exact
`systemctl --user show strata-qwen4-mtp.service -p InvocationID --value`
generation using `/usr/bin/python3 scripts/strata_release_external.py --profiles <file> --profile
<name> --invocation-id <exact-id>`. The command verifies the model and idle state
and signals only that generation; existing queued managed work can then continue.
Its endpoint or PID alone does not establish ownership. After a workbench crash, the
journal marks unfinished jobs unknown and records the managed transient unit
identity. A unit holding the inherited flock is reconciled automatically once its exit
is confirmed. Administrators can stop that exact verified idle unit when recovering
an orphan; never stop by executable name or reuse the journal to replay generation.

For rollback, wait for the queue to be idle, release any managed model through
its exact owned lease, restore the backed-up Workbench runtime and profiles, and
restart ComfyUI if it was running. Keep the independent Strata startup scripts
and saved original profile selection. The compatibility patch leaves the
standalone launch path intact.

The local real acceptance matrix is recorded in [Strata acceptance](strata-acceptance-20261210.md).
