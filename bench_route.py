"""Latency check for the router — the number quoted in README §2 (36 ms median).

    ROUTE_MODE=deberta ROUTE_DEB_THR=0.5 python bench_route.py --n 210

Needs the two DeBERTa dirs (deberta_route/, deberta_bal/) and a GPU. Reports median, p90
and mean in milliseconds; mean is inflated by cache writes and GC, so quote the median.
"""
import argparse
import statistics
import time

import route as R

QS = ["Delta in CBOE Data & Access Solutions rev from 2021-23.",
      "What are the main risk factors related to cybersecurity?",
      "How many shares were repurchased in fiscal 2023?",
      "Describe the competitive landscape in the payments industry."]


def main():
    ap = argparse.ArgumentParser(description="Router latency benchmark.")
    ap.add_argument("--n", type=int, default=210, help="number of route() calls")
    a = ap.parse_args()

    R.route("warmup", "warm up please")          # load both models + first CUDA kernels
    ts = []
    for i in range(a.n):
        q = QS[i % len(QS)]
        t = time.perf_counter()
        R.route(f"bench-{i}", f"{q} (variant {i})")   # unique uid+text ⇒ no cache hit
        ts.append((time.perf_counter() - t) * 1000)
    ts.sort()
    print(f"mode={R.MODE} n={len(ts)}  median {ts[len(ts)//2]:.1f} ms  "
          f"p90 {ts[int(len(ts) * 0.9)]:.1f} ms  mean {statistics.mean(ts):.1f} ms  "
          f"min {ts[0]:.1f} ms")


if __name__ == "__main__":
    main()
