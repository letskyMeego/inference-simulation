# Multi-Modal LLM Server Simulator

Discrete-event simulator for a multi-modal inference server
processing requests with images, context tokens, and text
generation. It estimates the minimal number of GPU accelerators
needed to serve a recorded request trace under SLA constraints.

## How It Works

Each request passes through three stages on a single GPU:

- **Stage 1** — image preprocessing
- **Stage 2** — context processing
- **Stage 3** — autoregressive token generation

Batching reduces compute cost using either `sqrt(batch)` or
`cbrt(batch)` scaling, while memory remains linear.

The simulator is **event-driven**: time advances only to the
next request arrival or GPU task completion.

## Continuous Batching

Continuous batching is implemented by rebuilding batches at
every scheduling point. Whenever a GPU becomes free, the
simulator re-evaluates the current system state and forms
new stage1, stage2, or decode batches instead of relying
on fixed batching windows.

This allows the system to adapt immediately to:
- newly arrived requests,
- completed tasks,
- freed memory,
- updated decode deadlines.

## Scheduler

The scheduler is greedy and priority-based:

**decode > stage2 > stage1**

This prioritizes active generation, which is the most
sensitive to per-token SLA violations. Stage 2 comes next
because it determines preprocessing latency, while Stage 1
has the lowest urgency.

All stages of a request stay on the same GPU.
No request migration is performed.

## Memory Model

Memory is tracked per stage, not as one lifetime peak:

- images occupy memory during stage1 and until stage2 completes,
- context stays in memory through generation,
- generated-token memory grows incrementally as decoding
  progresses,
- all memory is released when the request finishes.

This stage-aware approach avoids overestimating memory usage.

## Chunked Decode

Decode supports safe chunking: multiple decode steps may be
collapsed into a single simulation event when:

- the decode batch contains all currently generating requests
  on that GPU,
- one decode step already fits within the token SLA,
- no request would finish in the middle of the chunk,
- enough free memory remains for all generated tokens
  in the chunk.

This significantly reduces the number of simulation events
for long generations.

## Search for Minimal N

The simulator searches for the minimal number of accelerators
using binary search over `1..max_n`.

Note: this is a practical heuristic for the implemented greedy
scheduler. The reported value is the minimal N found for this
scheduling policy, not a theoretical global optimum across
all possible schedulers.

## Quick Start

```bash
python main.py trace.csv
python main.py trace.csv --batch-func cbrt --max-n 64
python main.py trace.csv --A 500 --B 1 --C 2 --M 24000 --K 1000 --P 10 --D 0.5
```

## Parameters

| Flag | Meaning | Default |
|------|---------|---------|
| `--A` | Stage1 time coefficient | 500.0 |
| `--B` | Stage2 time coefficient | 1.0 |
| `--C` | Decode-step time coefficient | 2.0 |
| `--X` | Memory per image (MB) | 128.0 |
| `--Y` | Memory per context token (MB) | 1.0 |
| `--Z` | Memory per generated token (MB) | 2.0 |
| `--M` | GPU memory (MB) | 24000.0 |
| `--K` | Compute capability | 1000.0 |
| `--P` | Max preprocessing TTFT (sec) | 10.0 |
| `--D` | Max token gap (sec) | 0.5 |
| `--batch-func` | `sqrt` or `cbrt` | `sqrt` |
| `--max-n` | Upper bound for accelerator search | 32 |

## Output

The simulator reports four metrics:

- **Preprocessing TTFT** — arrival to end of stage2
- **Total TTFT** — arrival to first generated token
- **Token gap (all tokens)** — every inter-token interval
- **Token gap (max per request)** — worst gap per request

For each metric: count, min, median, avg, max.

SLA violations are counted separately for preprocessing
TTFT (against P) and token gap (against D).

## Key Optimizations

- **Incremental memory** — GPU resident memory updated on
  state transitions, not recomputed from scratch
- **Split queues** — requests with and without images stored
  separately, eliminating redundant filtering
- **Stage-aware memory** — avoids pessimistic lifetime
  reservation
- **Safe chunked decode** — reduces event count for long
  generations
- **Event-driven simulation** — time jumps directly between
  arrivals and task completions

## Limitations

- Scheduler is greedy, not globally optimal
- Reported minimal N is for the implemented scheduling policy
- Prefill and decode do not overlap on the same GPU
- Requests do not migrate between GPUs
- Exact medians require storing all token gaps, which may be
  expensive for very large traces
