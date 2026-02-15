import os
import sys
import tempfile
import shutil

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vectordb import VectorDB
from vectordb.explain import explain_result, explain_hnsw_search


def main():
    print("=" * 60)
    print("  VectorDB — End-to-End Demo")
    print("=" * 60)

    # Create & populate
    print("\n▸ Creating VectorDB with cosine similarity...")
    db = VectorDB(index_type="hnsw", metric="cosine", M=8, ef_search=30, seed=42)

    categories = {
        "cat":    np.array([0.8, 0.1, 0.05, 0.05]),
        "dog":    np.array([0.7, 0.2, 0.05, 0.05]),
        "fish":   np.array([0.1, 0.1, 0.7, 0.1]),
        "bird":   np.array([0.3, 0.1, 0.1, 0.5]),
        "tiger":  np.array([0.85, 0.1, 0.03, 0.02]),
        "shark":  np.array([0.15, 0.05, 0.75, 0.05]),
        "eagle":  np.array([0.25, 0.1, 0.05, 0.6]),
        "wolf":   np.array([0.6, 0.3, 0.05, 0.05]),
    }

    for name, embedding in categories.items():
        db.add(embedding, metadata={"animal": name})
        print(f"  Added: {name} → {embedding.tolist()}")

    print(f"\n  Database contains {len(db)} vectors")

    # Search
    print("\n▸ Searching for animals similar to 'cat'...")
    query = categories["cat"]
    results = db.search(query, top_k=4)

    print(f"\n  {'Rank':<6} {'Animal':<10} {'Score':<10}")
    print(f"  {'─'*26}")
    for i, r in enumerate(results, 1):
        print(f"  {i:<6} {r.metadata['animal']:<10} {r.score:.4f}")

    # Explain
    print("\n▸ Explaining top result...")
    top = results[0]
    top_vec, _ = db.get(top.id)
    explanation = explain_result(query, top, top_vec, "cosine", results)

    print(f"  Score:   {explanation['score']:.4f}")
    print(f"  Rank:    {explanation['rank']}")
    print(f"  Metric:  {explanation['metric']} (higher is better: {explanation['higher_is_better']})")
    print(f"  Top contributing dimension: {explanation['top_contributing_dims']}")

    # HNSW search path
    print("\n▸ HNSW search path analysis...")
    trace = db.index.last_search_trace
    path_info = explain_hnsw_search(trace)

    print(f"  Entry point: node {path_info['entry_point']}")
    print(f"  Total distance computations: {path_info['total_distance_computations']}")
    for layer, info in path_info["layers_traversed"].items():
        print(f"  Layer {layer}: visited {info['nodes_visited']} nodes")

    # Persistence
    print("\n▸ Save → Load round-trip...")
    tmp_dir = tempfile.mkdtemp()
    save_path = os.path.join(tmp_dir, "animal_db")

    db.save(save_path)
    loaded_db = VectorDB.load(save_path)

    print(f"  Saved to: {save_path}")
    print(f"  Loaded DB: {loaded_db}")

    loaded_results = loaded_db.search(query, top_k=3)
    print(f"  Top result after load: {loaded_results[0].metadata['animal']} "
          f"(score={loaded_results[0].score:.4f})")

    shutil.rmtree(tmp_dir)

    # Compare index types
    print("\n▸ Comparing index types...")
    for idx_type in ["brute_force", "kdtree", "ivf", "hnsw"]:
        kwargs = {}
        if idx_type == "ivf":
            kwargs = {"n_clusters": 3, "n_probe": 3, "seed": 0}
        elif idx_type == "hnsw":
            kwargs = {"M": 8, "ef_search": 20, "seed": 0}

        test_db = VectorDB(index_type=idx_type, metric="cosine", **kwargs)
        for name, emb in categories.items():
            test_db.add(emb, {"animal": name})
        if idx_type in ("kdtree", "ivf"):
            test_db.build_index()

        res = test_db.search(query, top_k=3)
        top_animals = [r.metadata["animal"] for r in res]
        print(f"  {idx_type:<15} top-3: {', '.join(top_animals)}")

    print("\n" + "=" * 60)
    print("  Demo complete!")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
