# -*- coding: utf-8 -*-
"""从 .env 加载检索与嵌入配置。"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    openai_api_key: str
    openai_base_url: str
    embedding_model: str
    embedding_dimensions: int | None
    weight_bm25: float
    weight_graph: float
    weight_vector: float
    embedding_cache_dir: Path
    vector_min_score: float
    chat_model: str
    chat_base_url: str
    chat_api_key: str
    max_embedding_chars: int = 24000


def load_settings() -> Settings:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    base_url = os.getenv("OPENAI_BASE_URL", "").strip()
    model = os.getenv("EMBEDDING_MODEL", "text-embedding-3-large").strip()
    dims_raw = os.getenv("EMBEDDING_DIMENSIONS", "").strip()
    dimensions = int(dims_raw) if dims_raw.isdigit() else None
    cache_dir = PROJECT_ROOT / os.getenv("EMBEDDING_CACHE_DIR", "cache")
    vector_min = float(os.getenv("VECTOR_MIN_SCORE", "0.35"))

    chat_model = os.getenv("CHAT_MODEL", "qwen3.6-plus").strip()
    chat_base_url = os.getenv("CHAT_BASE_URL", "").strip() or base_url
    chat_api_key = os.getenv("CHAT_API_KEY", "").strip() or api_key

    return Settings(
        openai_api_key=api_key,
        openai_base_url=base_url,
        embedding_model=model,
        embedding_dimensions=dimensions,
        weight_bm25=float(os.getenv("WEIGHT_BM25", "0.35")),
        weight_graph=float(os.getenv("WEIGHT_GRAPH", "0.35")),
        weight_vector=float(os.getenv("WEIGHT_VECTOR", "0.30")),
        embedding_cache_dir=cache_dir,
        vector_min_score=vector_min,
        chat_model=chat_model,
        chat_base_url=chat_base_url,
        chat_api_key=chat_api_key,
    )


def require_embedding_settings(settings: Settings) -> None:
    if not settings.openai_api_key:
        raise ValueError(
            "构建向量索引需要 OPENAI_API_KEY，请复制 .env.example 为 .env 并填写。"
        )
    if not settings.openai_base_url:
        raise ValueError(
            "构建向量索引需要 OPENAI_BASE_URL（OpenAI 兼容接口地址）。"
        )
