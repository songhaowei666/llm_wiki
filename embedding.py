# -*- coding: utf-8 -*-
"""文档与查询的向量嵌入，持久化到文件。"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from openai import OpenAI

from config import Settings, require_embedding_settings

logger = logging.getLogger(__name__)

BATCH_SIZE = 24


def _chunk_vector_index_path(settings: Settings) -> Path:
    safe = settings.embedding_model.replace("/", "_").replace("-", "_").replace(".", "_")
    return settings.embedding_cache_dir / f"vector_index_{safe}.npz"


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


def load_or_build_chunk_embeddings(
    settings: Settings,
    chunk_ids: list[str],
    chunk_inputs: dict[str, str],
    *,
    force: bool = False,
) -> dict[str, np.ndarray] | None:
    """将 chunk 向量持久化到 .npz 文件；若已存在且 chunk_ids 一致则直接读取。"""
    path = _chunk_vector_index_path(settings)
    path.parent.mkdir(parents=True, exist_ok=True)

    chunk_ids_set = set(chunk_ids)

    if not force and path.exists():
        try:
            data = np.load(path, allow_pickle=False)
            stored_model = str(data["model"])
            stored_ids = list(data["chunk_ids"])
            if stored_model == settings.embedding_model and set(stored_ids) == chunk_ids_set:
                logger.info("向量索引已从 %s 加载，共 %d 个 chunk", path, len(chunk_ids))
                embeddings = data["embeddings"]
                return {chunk_id: embeddings[i] for i, chunk_id in enumerate(stored_ids)}
            logger.info("向量索引模型或 chunk 集合不一致，需要重建")
        except Exception as exc:
            logger.warning("加载向量索引失败: %s，将重建", exc)

    if not settings.openai_api_key or not settings.openai_base_url:
        return None

    openai_client = _create_client(settings)
    texts = [chunk_inputs[c] for c in chunk_ids]
    logger.info("调用嵌入 API，共 %d 个 chunk", len(texts))
    matrix = embed_texts(openai_client, settings, texts)

    np.savez_compressed(
        path,
        chunk_ids=np.array(chunk_ids),
        embeddings=np.array(matrix, dtype=np.float32),
        model=settings.embedding_model,
    )
    logger.info("向量索引已保存到 %s，共 %d 个 chunk", path, len(chunk_ids))
    return {chunk_id: matrix[i] for i, chunk_id in enumerate(chunk_ids)}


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
