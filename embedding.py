# -*- coding: utf-8 -*-
"""文档与查询的向量嵌入，持久化到 ChromaDB。"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from openai import OpenAI

from config import Settings, require_embedding_settings

if TYPE_CHECKING:
    import chromadb

logger = logging.getLogger(__name__)

BATCH_SIZE = 24

_chroma_client: "chromadb.Client | None" = None


def _get_chroma_client(settings: Settings) -> "chromadb.Client":
    global _chroma_client
    if _chroma_client is not None:
        return _chroma_client
    import chromadb
    _chroma_client = chromadb.PersistentClient(
        path=str(settings.embedding_cache_dir / "chroma_db")
    )
    return _chroma_client


def _collection_name(model: str) -> str:
    safe = model.replace("/", "_").replace("-", "_").replace(".", "_")
    return f"docs_{safe}"


def embedding_input(customer: str, system: str, doc_type: str, title: str, body_plain: str, max_chars: int) -> str:
    text = f"{customer} {system} {doc_type}\n{title}\n{body_plain}"
    if len(text) > max_chars:
        return text[:max_chars]
    return text


def _create_client(settings: Settings) -> OpenAI:
    require_embedding_settings(settings)
    return OpenAI(api_key=settings.openai_api_key, base_url=settings.openai_base_url)


def embed_texts(client: OpenAI, settings: Settings, texts: list[str]) -> np.ndarray:
    all_vectors: list[list[float]] = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        kwargs: dict = {"model": settings.embedding_model, "input": batch}
        if settings.embedding_dimensions is not None:
            kwargs["dimensions"] = settings.embedding_dimensions
        response = client.embeddings.create(**kwargs)
        ordered = sorted(response.data, key=lambda x: x.index)
        all_vectors.extend([item.embedding for item in ordered])
    return np.array(all_vectors, dtype=np.float32)


def embed_query(client: OpenAI, settings: Settings, query: str) -> np.ndarray:
    vectors = embed_texts(client, settings, [query])
    return vectors[0]


def load_or_build_embeddings(
    settings: Settings,
    doc_ids: list[str],
    doc_inputs: dict[str, str],
    *,
    force: bool = False,
) -> dict[str, np.ndarray]:
    """将文档向量存入 ChromaDB；若已存在且 doc_ids 一致则直接读取。"""
    client = _get_chroma_client(settings)
    collection = client.get_or_create_collection(
        name=_collection_name(settings.embedding_model),
        metadata={"model": settings.embedding_model},
    )

    existing_ids = set(collection.get()["ids"]) if collection.count() > 0 else set()
    doc_ids_set = set(doc_ids)

    if not force and existing_ids == doc_ids_set:
        logger.info("ChromaDB 向量已存在，直接加载 %d 条", len(doc_ids))
        result: dict[str, np.ndarray] = {}
        for doc_id in doc_ids:
            res = collection.get(ids=[doc_id], include=["embeddings"])
            vec = res["embeddings"][0]
            result[doc_id] = np.array(vec, dtype=np.float32)
        return result

    # 需要重新生成
    openai_client = _create_client(settings)
    texts = [doc_inputs[d] for d in doc_ids]
    logger.info("调用嵌入 API，共 %d 篇文档", len(texts))
    matrix = embed_texts(openai_client, settings, texts)

    # 清空旧数据
    if existing_ids:
        collection.delete(ids=list(existing_ids))

    # 批量写入 ChromaDB
    batch_size = 100
    for i in range(0, len(doc_ids), batch_size):
        batch_ids = doc_ids[i : i + batch_size]
        batch_embeddings = matrix[i : i + batch_size].tolist()
        batch_documents = [doc_inputs[d] for d in batch_ids]
        collection.add(
            ids=batch_ids,
            embeddings=batch_embeddings,
            documents=batch_documents,
        )

    logger.info("ChromaDB 向量已写入 %d 条", len(doc_ids))
    return {doc_id: matrix[i] for i, doc_id in enumerate(doc_ids)}


def cosine_scores(
    query_vec: np.ndarray,
    doc_embeddings: dict[str, np.ndarray],
    doc_ids_ordered: list[str],
) -> dict[str, float]:
    if not doc_ids_ordered:
        return {}
    matrix = np.stack([doc_embeddings[d] for d in doc_ids_ordered])
    # query_vec 和 matrix 都已是 L2 归一化（OpenAI embedding 默认已归一化）
    scores = matrix @ query_vec
    min_s = float(scores.min())
    max_s = float(scores.max())
    result: dict[str, float] = {}
    for i, doc_id in enumerate(doc_ids_ordered):
        raw = float(scores[i])
        if max_s > min_s:
            norm = (raw - min_s) / (max_s - min_s)
        else:
            norm = 0.0
        if norm > 0:
            result[doc_id] = norm
    return result
