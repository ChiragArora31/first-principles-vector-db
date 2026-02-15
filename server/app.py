# REST API server for VectorDB with document chunking and TF-IDF search.

from __future__ import annotations

import os
import sys
import time
import uuid
import logging
from datetime import datetime, timezone

from flask import Flask, request, jsonify

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vectordb import VectorDB
from vectordb.text import TFIDFVectorizer, tokenize
from vectordb.chunker import chunk_text
from server.seed_data import SEED_DOCUMENTS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-5s │ %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("vectordb.api")

app = Flask(__name__)


class Library:

    def __init__(self, name: str, description: str = ""):
        self.name = name
        self.description = description
        self.created_at = datetime.now(timezone.utc).isoformat()
        self.db = VectorDB(index_type="hnsw", metric="cosine", M=16, ef_construction=100, ef_search=50, seed=42)
        self.vectorizer = TFIDFVectorizer(max_features=1024, max_df_ratio=1.0)
        self.documents: list[dict] = []
        self.chunks: list[dict] = []
        self._is_indexed = False

    def add_document(self, text: str, metadata: dict = None) -> dict:
        metadata = metadata or {}
        doc_id = str(uuid.uuid4())[:8]

        doc_record = {
            "doc_id": doc_id,
            "text_preview": text[:150] + "..." if len(text) > 150 else text,
            "metadata": metadata,
            "added_at": datetime.now(timezone.utc).isoformat(),
        }
        self.documents.append(doc_record)

        doc_chunks = chunk_text(
            text,
            chunk_size=200,
            overlap=50,
            metadata=metadata,
            doc_id=doc_id,
        )

        for chunk in doc_chunks:
            self.chunks.append({
                "chunk_id": chunk.chunk_id,
                "text": chunk.text,
                "metadata": chunk.metadata,
                "doc_id": chunk.doc_id,
                "chunk_index": chunk.chunk_index,
            })

        self._is_indexed = False
        return doc_record

    def build_index(self):
        if len(self.chunks) == 0:
            return

        self.db = VectorDB(index_type="hnsw", metric="cosine", M=16, ef_construction=100, ef_search=50, seed=42)

        texts = [c["text"] for c in self.chunks]
        self.vectorizer.fit(texts)
        vectors = self.vectorizer.transform(texts)

        for i, chunk in enumerate(self.chunks):
            self.db.add(vectors[i], metadata={
                "chunk_id": chunk["chunk_id"],
                "doc_id": chunk["doc_id"],
                "chunk_index": chunk["chunk_index"],
                **chunk["metadata"],
            })

        self._is_indexed = True
        log.info(f"Library '{self.name}': indexed {len(self.chunks)} chunks, vocab={self.vectorizer.vocabulary_size}")

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        if not self._is_indexed:
            self.build_index()

        if len(self.chunks) == 0:
            return []

        query_vec = self.vectorizer.transform([query])[0]
        results = self.db.search(query_vec, top_k=top_k)

        output = []
        for r in results:
            chunk_id = r.metadata.get("chunk_id", "")
            chunk_text_str = ""
            for c in self.chunks:
                if c["chunk_id"] == chunk_id:
                    chunk_text_str = c["text"]
                    break

            output.append({
                "chunk_id": chunk_id,
                "similarity": round(float(r.score), 10),
                "text": chunk_text_str,
                "metadata": {k: v for k, v in r.metadata.items()
                             if k not in ("chunk_id", "doc_id", "chunk_index")},
            })

        return output


libraries: dict[str, Library] = {}


def seed_default_library():
    lib_name = "ai_knowledge"
    if lib_name in libraries:
        return

    log.info(f"Seeding library '{lib_name}' with {len(SEED_DOCUMENTS)} documents...")
    lib = Library(lib_name, description="AI & ML knowledge base — LLMs, transformers, RAG, agents, vibecoding, and more")
    libraries[lib_name] = lib

    for doc in SEED_DOCUMENTS:
        lib.add_document(doc["text"], doc["metadata"])

    lib.build_index()
    log.info(f"Library '{lib_name}' ready: {len(lib.chunks)} chunks indexed")


@app.route("/health", methods=["GET"])
def health_check():
    return jsonify({
        "status": "healthy",
        "service": "VectorDB API",
        "version": "1.0.0",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "libraries_loaded": len(libraries),
    })


@app.route("/api/v1/libraries", methods=["GET"])
def list_libraries():
    result = []
    for name, lib in libraries.items():
        result.append({
            "name": lib.name,
            "description": lib.description,
            "documents": len(lib.documents),
            "chunks": len(lib.chunks),
            "created_at": lib.created_at,
        })

    return jsonify({
        "libraries": result,
        "total": len(result),
    })


@app.route("/api/v1/libraries", methods=["POST"])
def create_library():
    data = request.get_json(silent=True) or {}
    name = data.get("name", "").strip().lower().replace(" ", "_")
    description = data.get("description", "")

    if not name:
        return jsonify({"error": "Library name is required"}), 400

    if name in libraries:
        return jsonify({"error": f"Library '{name}' already exists"}), 409

    lib = Library(name, description)
    libraries[name] = lib
    log.info(f"Created library '{name}'")

    return jsonify({
        "message": f"Library '{name}' created successfully",
        "library": {
            "name": lib.name,
            "description": lib.description,
            "created_at": lib.created_at,
        }
    }), 201


@app.route("/api/v1/libraries/<name>", methods=["DELETE"])
def delete_library(name: str):
    if name not in libraries:
        return jsonify({"error": f"Library '{name}' not found"}), 404

    del libraries[name]
    log.info(f"Deleted library '{name}'")

    return jsonify({"message": f"Library '{name}' deleted successfully"})


@app.route("/api/v1/libraries/<name>/documents", methods=["POST"])
def add_document(name: str):
    if name not in libraries:
        return jsonify({"error": f"Library '{name}' not found"}), 404

    data = request.get_json(silent=True) or {}
    text = data.get("text", "").strip()
    metadata = data.get("metadata", {})

    if not text:
        return jsonify({"error": "Document text is required"}), 400

    lib = libraries[name]
    doc_record = lib.add_document(text, metadata)
    log.info(f"Added document '{doc_record['doc_id']}' to library '{name}'")

    return jsonify({
        "message": "Document added successfully",
        "document": doc_record,
        "note": "Run a search to trigger re-indexing, or it will happen automatically.",
    }), 201


@app.route("/api/v1/libraries/<name>/search", methods=["POST"])
def search_library(name: str):
    if name not in libraries:
        return jsonify({"error": f"Library '{name}' not found"}), 404

    data = request.get_json(silent=True) or {}
    query = data.get("query", "").strip()
    top_k = data.get("top_k", 5)

    if not query:
        return jsonify({"error": "Query text is required"}), 400

    lib = libraries[name]
    t0 = time.perf_counter()
    results = lib.search(query, top_k=top_k)
    latency_ms = (time.perf_counter() - t0) * 1000

    log.info(f"Search '{query[:50]}...' in '{name}': {len(results)} results in {latency_ms:.1f}ms")

    return jsonify({
        "query": query,
        "results": results,
        "total_results": len(results),
        "latency_ms": round(latency_ms, 2),
    })


@app.route("/api/v1/libraries/<name>/stats", methods=["GET"])
def library_stats(name: str):
    if name not in libraries:
        return jsonify({"error": f"Library '{name}' not found"}), 404

    lib = libraries[name]

    categories = {}
    for chunk in lib.chunks:
        cat = chunk["metadata"].get("category", "unknown")
        categories[cat] = categories.get(cat, 0) + 1

    return jsonify({
        "name": lib.name,
        "description": lib.description,
        "documents": len(lib.documents),
        "chunks": len(lib.chunks),
        "vocabulary_size": lib.vectorizer.vocabulary_size,
        "index_type": "hnsw",
        "metric": "cosine",
        "is_indexed": lib._is_indexed,
        "category_distribution": categories,
        "created_at": lib.created_at,
    })


if __name__ == "__main__":
    seed_default_library()

    print()
    print("VectorDB API Server")
    print(f"  Listening on http://0.0.0.0:6900")
    print()

    app.run(host="0.0.0.0", port=6900, debug=False)
