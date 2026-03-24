import argparse
import csv
import statistics
from datetime import datetime
from typing import List, Optional

from models import Config, Request, EPS
from simulator import Simulator

def parse_trace(csv_path: str) -> List[Request]:
    rows = []
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        raw = list(csv.DictReader(f))

    if not raw:
        return rows
    parsed = []
    for i, row in enumerate(raw):
        ts = datetime.fromisoformat(row["TIMESTAMP"].replace("Z", "+00:00"))
        parsed.append((i, ts, row))

    base_ts = min(ts for _, ts, _ in parsed)
    for i, ts, row in parsed:
        arrival = (ts - base_ts).total_seconds()
        rows.append(
            Request(
                request_id=i,
                arrival_time=arrival,
                num_images=int(row["NumImages"]),
                context_tokens=int(row["ContextTokens"]),
                generated_tokens=int(row["GeneratedTokens"]),
            )
        )

    rows.sort(key=lambda r: r.arrival_time)
    return rows

def find_min_n_binary(
    requests: List[Request], cfg: Config) -> Optional[Simulator]:
    l = 1
    h = cfg.search_max_n
    best_sim = None
    sim = Simulator(requests, cfg, h)
    if not (sim.run() and sim.sla_ok()):
        return None

    best_sim = sim
    while l < h:
        mid = (l + h) // 2

        sim = Simulator(requests, cfg, mid)
        ok = sim.run() and sim.sla_ok()
        if ok:
            h = mid
            best_sim = sim
        else:
            l = mid + 1

    if best_sim is None or best_sim.n_accelerators != l:
        best_sim = Simulator(requests, cfg, l)
        best_sim.run()

    return best_sim

def print_stats(
    name: str, values: List[float], limit: Optional[float] = None) -> None:
    s = {
        "min": min(values),
        "max": max(values),
        "avg": sum(values) / len(values),
        "median": statistics.median(values),
        "count": len(values),
    }

    print(
        f"{name}: "
        f"count={s['count']}, "
        f"min={s['min']:.6f}, "
        f"median={s['median']:.6f}, "
        f"avg={s['avg']:.6f}, "
        f"max={s['max']:.6f}"
    )

def print_report(sim: Simulator, n: int) -> None:
    reqs = [sim.requests[i] for i in sorted(sim.requests)]
    preprocess_ttfts = [
        r.preprocess_ttft() for r in reqs
        if r.preprocess_ttft() is not None
    ]
    total_ttfts = [
        r.first_token_time - r.arrival_time
        for r in reqs
        if r.first_token_time is not None
    ]
    all_token_gaps = [gap for r in reqs for gap in r.token_gaps]
    per_req_max_gap = [r.max_token_gap() for r in reqs if r.token_gaps]

    print(f"\nMinimal accelerators: {n}")
    print(
        f"Completed: "
        f"{sum(1 for r in reqs if r.finish_time is not None)}/{len(reqs)}"
    )
    print(f"SLA OK: {sim.sla_ok()}")

    print_stats(
        "\nPreprocess TTFT (arrival -> stage2_end)",
        preprocess_ttfts,
        sim.cfg.P,
    )
    print_stats(
        "Total TTFT (arrival -> first token)",
        total_ttfts,
    )
    print_stats(
        "Token gap T (all tokens)",
        all_token_gaps,
        sim.cfg.D,
    )
    print_stats(
        "Token gap T (max per request)",
        per_req_max_gap,
        sim.cfg.D,
    )

def print_trace_info(trace: List[Request], cfg: Config) -> None:
    total_img = sum(r.num_images for r in trace)
    total_ctx = sum(r.context_tokens for r in trace)
    total_gen = sum(r.generated_tokens for r in trace)

    print(f"\nTrace: {len(trace)} requests")
    print(f"Total: {total_img} images, {total_ctx} ctx tokens, {total_gen} gen tokens")

    heaviest = max(
        trace,
        key=lambda r: (
            r.num_images * cfg.X
            + r.context_tokens * cfg.Y
            + r.generated_tokens * cfg.Z
        ),
    )
    peak = (
        heaviest.num_images * cfg.X
        + heaviest.context_tokens * cfg.Y
        + heaviest.generated_tokens * cfg.Z
    )
    print(
        f"Heaviest: req#{heaviest.request_id} = {peak:.0f} MB "
        f"({heaviest.num_images} img, {heaviest.context_tokens} ctx, "
        f"{heaviest.generated_tokens} gen)"
    )
    print()

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("csv", help="Path to CSV trace file")
    parser.add_argument("--A", type=float, default=20.0)
    parser.add_argument("--B", type=float, default=0.01)
    parser.add_argument("--C", type=float, default=10.0)
    parser.add_argument("--X", type=float, default=8.0)
    parser.add_argument("--Y", type=float, default=0.01)
    parser.add_argument("--Z", type=float, default=0.01)
    parser.add_argument("--M", type=float, default=80000.0)
    parser.add_argument("--K", type=float, default=3000.0)
    parser.add_argument("--P", type=float, default=10.0)
    parser.add_argument("--D", type=float, default=1.5)
    parser.add_argument("--batch-func", choices=["sqrt", "cbrt"], default="cbrt")
    parser.add_argument("--max-n", type=int, default=8)

    args = parser.parse_args()
    cfg = Config(
        A=args.A, B=args.B, C=args.C,
        X=args.X, Y=args.Y, Z=args.Z,
        M=args.M, K=args.K,
        P=args.P, D=args.D,
        batch_func=args.batch_func,
        search_max_n=args.max_n,
    )

    trace = parse_trace(args.csv)
    print(f"Config: A={cfg.A} B={cfg.B} C={cfg.C} K={cfg.K}")
    print(f"Memory: X={cfg.X} Y={cfg.Y} Z={cfg.Z} M={cfg.M}")
    print(f"SLA:    P={cfg.P}s D={cfg.D}s")
    print(f"Batch:  {cfg.batch_func}")
    print(f"Search: binary max_n={args.max_n}")
    print_trace_info(trace, cfg)

    print(f"Start search:")
    sim = find_min_n_binary(trace, cfg)

    if sim is not None:
        print_report(sim, sim.n_accelerators)
    else:
        print(f"\nNo feasible solution for N <= {cfg.search_max_n}")
        return
       
if __name__ == "__main__":
    main()