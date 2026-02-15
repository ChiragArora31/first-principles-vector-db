# Split text into overlapping word-count-based chunks for vector indexing.

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class Chunk:
    chunk_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    doc_id: Optional[str] = None
    chunk_index: int = 0
    total_chunks: int = 1


def chunk_text(
    text: str,
    chunk_size: int = 200,
    overlap: int = 50,
    metadata: Optional[dict[str, Any]] = None,
    doc_id: Optional[str] = None,
) -> list[Chunk]:
    words = text.split()
    if len(words) == 0:
        return []

    metadata = metadata or {}
    doc_id = doc_id or str(uuid.uuid4())[:8]

    if len(words) <= chunk_size:
        return [Chunk(
            chunk_id=f"{doc_id}_c0",
            text=text.strip(),
            metadata=metadata,
            doc_id=doc_id,
            chunk_index=0,
            total_chunks=1,
        )]

    chunks = []
    step = max(1, chunk_size - overlap)
    starts = list(range(0, len(words), step))

    if len(starts) > 1 and (len(words) - starts[-1]) < overlap:
        starts.pop()

    for i, start in enumerate(starts):
        end = min(start + chunk_size, len(words))
        chunk_text_str = " ".join(words[start:end])

        chunks.append(Chunk(
            chunk_id=f"{doc_id}_c{i}",
            text=chunk_text_str,
            metadata={**metadata},
            doc_id=doc_id,
            chunk_index=i,
            total_chunks=len(starts),
        ))

    for chunk in chunks:
        chunk.total_chunks = len(chunks)

    return chunks
