import sys
import os
import time
import argparse

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vectordb import VectorDB


def measure_recall(bf_results, index_results):
    gt_ids = set(r.id for r in bf_results)
    test_ids = set(r.id for r in index_results)
    if len(gt_ids) == 0:
        return 1.0
    return len(gt_ids & test_ids) / len(gt_ids)


def run_benchmark(n_vectors=5000, dim=64, n_queries=50, top_k=10):
    np.random.seed(42)
    vectors = np.random.randn(n_vectors, dim).astype(np.float32)
    queries = np.random.randn(n_queries, dim).astype(np.float32)

    configs = [
        ("brute_force", {"metric": "cosine"}),
        ("kdtree", {"metric": "cosine"}),
        ("ivf", {"metric": "cosine", "n_clusters": int(np.sqrt(n_vectors)), "n_probe": 8, "seed": 42}),
        ("hnsw", {"metric": "cosine", "M": 16, "ef_construction": 100, "ef_search": 50, "seed": 42}),
    ]

    print(f"\n{'='*70}")
    print(f"  VectorDB Benchmark")
    print(f"  {n_vectors:,} vectors × {dim}D × {n_queries} queries × top-{top_k}")
    print(f"{'='*70}\n")

    results_table = []

    gt_db = VectorDB(index_type="brute_force", metric="cosine")
    for v in vectors:
        gt_db.add(v)
    gt_results = [gt_db.search(q, top_k=top_k) for q in queries]

    for index_type, kwargs in configs:
        print(f"  Testing {index_type}...", end=" ", flush=True)

        db = VectorDB(index_type=index_type, **kwargs)
        t0 = time.perf_counter()
        for v in vectors:
            db.add(v)
        if index_type in ("kdtree", "ivf"):
            db.build_index()
        build_time = time.perf_counter() - t0

        latencies = []
        recalls = []
        for i, q in enumerate(queries):
            t0 = time.perf_counter()
            res = db.search(q, top_k=top_k)
            latencies.append(time.perf_counter() - t0)
            recalls.append(measure_recall(gt_results[i], res))

        latencies_ms = [l * 1000 for l in latencies]
        avg_recall = np.mean(recalls)
        p50 = np.percentile(latencies_ms, 50)
        p95 = np.percentile(latencies_ms, 95)

        results_table.append({
            "index": index_type,
            "build_s": build_time,
            "p50_ms": p50,
            "p95_ms": p95,
            "recall": avg_recall,
        })

        print(f"done ({build_time:.2f}s build)")

    print(f"\n{'─'*70}")
    print(f"  {'Index':<15} {'Build (s)':>10} {'p50 (ms)':>10} {'p95 (ms)':>10} {'Recall@10':>10}")
    print(f"{'─'*70}")
    for row in results_table:
        print(
            f"  {row['index']:<15} "
            f"{row['build_s']:>10.3f} "
            f"{row['p50_ms']:>10.3f} "
            f"{row['p95_ms']:>10.3f} "
            f"{row['recall']:>10.3f}"
        )
    print(f"{'─'*70}\n")

    bf = results_table[0]
    for row in results_table[1:]:
        speedup = bf["p50_ms"] / row["p50_ms"] if row["p50_ms"] > 0 else float("inf")
        print(f"  {row['index']:>12} is {speedup:.1f}× {'faster' if speedup > 1 else 'slower'} "
              f"than brute-force with {row['recall']:.1%} recall")

    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark vector DB indexes")
    parser.add_argument("--n", type=int, default=5000, help="Number of vectors")
    parser.add_argument("--dim", type=int, default=64, help="Vector dimensions")
    parser.add_argument("--queries", type=int, default=50, help="Number of queries")
    parser.add_argument("--top-k", type=int, default=10, help="Top-K results")
    args = parser.parse_args()

    run_benchmark(n_vectors=args.n, dim=args.dim, n_queries=args.queries, top_k=args.top_k)
