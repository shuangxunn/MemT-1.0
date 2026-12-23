# FreeInference Nano MemT fairness replay

This experiment replays the existing FreeInference W1 trace window through
Nano, measuring each user's TTFT and Mem admission path. The release contains
anonymous users, explicit sessions, request start and source end times, token
counts, and source TTFT, but no prompt text. Replay content is therefore
synthetic and matches the input/output token lengths. The source end time is
ignored when selecting or scheduling requests; each replay's end is the time
Nano actually completes inference.

## Window and arrivals

The earlier W1 measurement began at 2026-06-21 18:35 Asia/Shanghai and ran to
19:35, with warmup from 18:05. This run preserves the same W1 start and uses
the previously selected shorter interval: warmup requests start in
18:30–18:35 and measurement requests start in 18:35–18:45. Both intervals are
half open, selected solely by `start_ms`. This slice is recalculated from the
verified daily shard rather than assuming that the older 60-minute counts
apply to it.

Tenant identity is `user_id`; a MemT session key hashes `(user_id, session_id)`
so sessions remain distinct across users. Requests are sorted by `start_ms`,
then their original order in the shard. The trace's `end_ms` is not parsed by
the replay loader. A measurement request that Nano completes after 18:45 is
still retained and measured through actual completion. A same-session arrival
waits for its previous Nano request to finish before using that session.

The daily shard is the previously audited
`release/2026-06-21_2026-06-27/traces/2026-06-21.jsonl.zst`, verified against
SHA-256
`6febe1f01df542cae13daa2e509d22d1a86b78b22bfad21ef4f44b027c549e53`. It has
the 867-request 60-minute W1 window and 451-request 30-minute W1 warmup in
the broader audit. The 5+10-minute subset used here produces its own user,
session, and request counts in `trace_metadata.json`.

## Synthetic input and context budget

Input lengths come from `provider_tokens.prompt`; output targets come from
`provider_tokens.completion`. A first turn uses a repeated ordinary Nano token
to fill the requested input length. A later turn preserves its prior synthetic
prompt and actual generated answer, then fills the new suffix to the recorded
length. The loader does not use the source response end time to determine how
long the replay runs.

The total prompt-plus-output budget is 262,144 tokens and output is capped at
65,536. These limits cannot be reached together. The preflight separately
checks 262,143 input + 1 output and 1 input + 65,536 output. Requests that
exceed a budget are capped and their invocation keys are recorded separately
for input/context and output clipping. Zero-token source outputs are replayed
with one output token and counted. FreeInference's cached-token field is a
source covariate only; it is not treated as Mem hit evidence.

## Sustainable service rate and trace scaling

Nano runs at TP2/DP1/EP1 on two H20 GPUs. The Mem pool is `59 + 1 = 60` slots
per DP rank. The second capacity term is not a transaction-count limit. CPU
backing is 50 GiB per rank. The server has 60 running-request slots and a
262,144-token context. Before calibration, two exact-edge requests check the
longest input and output budgets.

The sustainable rate `mu` is measured as successful completions over a
ten-minute measurement after a five-minute warmup, using bounded closed-loop
concurrency of 60. Request lengths cycle through the selected measurement
window and every session present in the selected 15 minutes is represented.
Each completion frees a worker before its next request, so calibration does
not build an unbounded client queue. Per-minute completion counts are saved.

For `N` requests whose starts fall in the ten-minute source measurement,

```text
source_rate = N / 600
target_rate = 0.5 * mu
s = source_rate / target_rate
replay_arrival = (source_start - warmup_start) * s
```

All request starts, including the five-minute warmup, get the same time-axis
factor. This preserves request ordering, bursts, tenant/session ownership, and
token-length pairs while changing offered rate. The measurement lasts `600*s`
seconds on the replay clock and warmup lasts `300*s`; preserving request count
while scaling arrival gaps necessarily changes wall-clock duration.

## Measurements

Each request record includes the actual inference service terminal event time,
scheduled arrival to that event duration, client wait, first-token TTFT, server-side first-token
latency, actual generated token count, and MemT's `O_seconds`,
`W_admit_seconds`, `T_wb_seconds`, and `T_restore_seconds` with TP-rank
breakdown. The per-user summary includes mean/p50/p95/p99 TTFT, source TTFT,
service completion duration, the per-request critical path
`T_wb_seconds + T_restore_seconds` averaged by user, Mem path averages and p99, request success counts,
token-length covariates, and synthetic-prefix clipping.

The request end timestamp is captured when the terminal SSE event is received
from the MemT inference service. The dataset's `end_ms` is ignored and is not
used for scheduling, completion, service duration, or any per-user statistic.

No static isolation run is included. The result reports observed per-user
latencies and Mem-path costs without claiming counterfactual sharing benefit.
Synthetic prompts and source prefix-cache counts remain labeled separately
from measured MemT state and cache behavior.

## Run

Run from `/workspace/imr-v1/inference` in `memt-dev`. The prepare step downloads
only the 1.9 MB daily shard, verifies its SHA-256, and saves the selected rows.

```sh
python -m pip install zstandard==0.25.0
python experiments/freeinference_fairness/runner.py prepare
python experiments/freeinference_fairness/runner.py calibrate \
  --trace experiments/freeinference_fairness/results/<run>/source_window.jsonl
python experiments/freeinference_fairness/runner.py replay \
  --trace experiments/freeinference_fairness/results/<run>/source_window.jsonl --mu <measured-rps>
```

If `--gpus` is omitted, the runner chooses two currently idle GPU UUIDs and
checks them again immediately before startup. Run logs, request rows, metrics,
status samples, shard, and exact server settings stay under ignored
`results/`.
