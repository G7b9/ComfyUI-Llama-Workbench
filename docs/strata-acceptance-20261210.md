# Strata integration acceptance, 2026-12-10

## Real model results

| Profile | Runtime context | Input count | Reported prompt tokens | Outcome |
| --- | ---: | ---: | ---: | --- |
| `strata-q4-256k` | 262,400 | 28 | 28 | completed |
| `strata-q4-1m` | 1,048,576 | 28 | 28 | completed |
| `strata-q5-256k` | 262,400 | 28 | 28 | completed |
| `strata-iq4-256k` | 262,400 | 28 | 28 | completed |
| `strata-iq4-1m` | 1,048,576 | 28 | 28 | completed |
| `llama-turbo` | 147,456 | 17 | 17 | completed |
| NInfer (GSQ) | 262,144 | 17 | 17 | completed |

All seven profiles used their actual loaded model, returned `OK`, and the final lease was released. The five Strata profiles passed their pinned artifact checks.

Strata Q4 256K structured JSON test counted 123 tokens and the real response reported 123 prompt tokens. The validated output was `{"answer":"ok"}`. The blue test image counted 53 tokens, the response reported 53, and the model identified blue.

## Full-window and failure-recovery results

- Q4 1M counted 1,048,028 input tokens, and actual inference reported 1,048,028. The model generated 2 tokens successfully.
- With the eight-token reserve, 540 output tokens were available. A request exceeding this budget by one token was rejected before generation.
- After the exact managed systemd instance was stopped, the next request created a new invocation and completed.

## Native ComfyUI worker

- GPU lock contention, cancellation, a subsequent queued job and the public token-count API passed on worker PID 666771. The managed Strata unit was observed holding the inherited flock descriptor.
- Two consecutive text jobs reused PID 705781 and the actual image graph completed. The next text job used PID 763846.
- The H3 API export with synthetic reference images and the existing 8192-token output budget completed video sampling. A following text job completed with the same native worker.
- An initial cancellation test caught an uninitialized native executor history; the fix was verified in a subsequent real run.
- An initial H3 request with the exported unlimited token setting was rejected; the test graph was updated to a positive output reservation of 8192 tokens. The original graph was preserved.

## Regression

- Workbench: 493 tests passed on the final source, including the cancellation regression and automatic confirmed-death reconciliation.
- Strata existing structured and thinking HTTP tests: 30 passed.

The independent Q4 1M service and LAN proxy were restored and verified active. ComfyUI was returned to its original stopped state after its test worker and GPU lease were released.

Private raw acceptance records were retained locally outside version control.
