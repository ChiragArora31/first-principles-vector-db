# Save/load VectorDB to disk. Vectors are stored as .npy, everything else as JSON.

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np


def save(db: Any, path: str) -> None:
    save_dir = Path(path)
    save_dir.mkdir(parents=True, exist_ok=True)

    store = db._store

    config = {
        "index_type": db._index_type,
        "metric": db._metric,
        "dim": store.dim,
        "count": len(store),
    }

    index = db._index
    index_params = {}
    if hasattr(index, "_n_clusters"):
        index_params["n_clusters"] = index._n_clusters
        index_params["n_probe"] = index._n_probe
    if hasattr(index, "_M"):
        index_params["M"] = index._M
        index_params["ef_construction"] = index._ef_construction
        index_params["ef_search"] = index._ef_search
    config["index_params"] = index_params

    with open(save_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    if len(store) > 0:
        all_vectors = store.get_all_vectors()
        np.save(save_dir / "vectors.npy", all_vectors)

    all_ids = store.get_all_ids()
    metadata_dict = {}
    for vec_id in all_ids:
        meta = store.get_metadata(vec_id)
        metadata_dict[str(vec_id)] = meta

    with open(save_dir / "metadata.json", "w") as f:
        json.dump(metadata_dict, f, indent=2)

    with open(save_dir / "ids.json", "w") as f:
        json.dump([int(i) for i in all_ids], f)


def load(path: str) -> Any:
    from vectordb.db import VectorDB

    save_dir = Path(path)

    with open(save_dir / "config.json") as f:
        config = json.load(f)

    index_type = config["index_type"]
    metric = config["metric"]
    dim = config.get("dim")
    index_params = config.get("index_params", {})

    db = VectorDB(
        index_type=index_type,
        metric=metric,
        dim=dim,
        **index_params,
    )

    count = config.get("count", 0)
    if count == 0:
        return db

    vectors = np.load(save_dir / "vectors.npy")

    with open(save_dir / "metadata.json") as f:
        metadata_dict = json.load(f)

    with open(save_dir / "ids.json") as f:
        original_ids = json.load(f)

    for i, vec_id in enumerate(original_ids):
        meta = metadata_dict.get(str(vec_id), {})
        db.add(vectors[i], meta)

    db.build_index()

    return db
