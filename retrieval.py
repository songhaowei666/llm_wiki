# -*- coding: utf-8 -*-
"""LLM Wiki 文档检索：BM25 关键词 + Wiki 图谱 + 向量。"""

from __future__ import annotations

import logging
import math
import pickle
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import jieba
import numpy as np
from rank_bm25 import BM25Okapi

from config import Settings, load_settings
from embedding import (
    cosine_scores,
    embed_query,
    load_or_build_chunk_embeddings,
)

jieba.setLogLevel(logging.WARNING)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DIR = PROJECT_ROOT / "Raw"
WIKI_CONCEPT_DIR = PROJECT_ROOT / "Wiki" / "concept"
WIKI_ENTITY_DIR = PROJECT_ROOT / "Wiki" / "entity"

PREVIEW_MAX_LEN = 1200

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# 实体/图谱通道分数 boost，使实体命中的文档在合并排序时更有竞争力
ENTITY_SCORE_BOOST = 1.5

# 单次查询中实体/图谱通道最多进入合并列表的文档数，防止宽泛实体词霸屏
ENTITY_MAX_RESULTS = 5

WIKILINK_PATTERN = re.compile(
    r"\[\[([^\]|#]+)(?:\|[^\]]+)?(?:#[^\]]+)?\]\]"
)
FREQUENCY_PATTERN = re.compile(r"出现频次:\s*(\d+)")
DATE_PATTERN = re.compile(r"^\d{8}$")

CODE_BLOCK_PATTERN = re.compile(r"```[\s\S]*?```", re.MULTILINE)
HTML_TAG_PATTERN = re.compile(r"<[^>]+>")


@dataclass
class RawDocument:
    doc_id: str
    path: str
    customer: str
    system: str
    doc_type: str
    date: str
    title: str
    body_plain: str
    wikilinks: list[str]
    raw_content: str = ""


@dataclass
class WikiTerm:
    name: str
    kind: Literal["concept", "entity"]
    frequency: int
    path: str


@dataclass
class DocumentChunk:
    chunk_id: str
    doc_id: str
    index: int
    text: str


@dataclass
class SearchResult:
    doc_id: str
    chunk_id: str
    chunk_index: int
    path: str
    title: str
    score: float
    snippet: str
    match_reasons: list[str]
    customer: str = ""
    system: str = ""
    doc_type: str = ""
    date: str = ""
    similarity_percent: float = 0.0
    content_preview: str = ""


@dataclass
class QueryContext:
    raw: str
    tokens: list[str]
    keywords: list[str]
    wiki_terms: list[WikiTerm]
    orphan_tokens: list[str]


@dataclass
class IndexState:
    documents: dict[str, RawDocument] = field(default_factory=dict)
    wiki_terms: dict[str, WikiTerm] = field(default_factory=dict)
    inverted_wikilink: dict[str, set[str]] = field(default_factory=dict)
    chunks: dict[str, DocumentChunk] = field(default_factory=dict)
    chunk_ids_ordered: list[str] = field(default_factory=list)
    chunk_bm25: BM25Okapi | None = None
    chunk_embeddings: dict[str, np.ndarray] = field(default_factory=dict)
    embedding_model: str | None = None
    settings: Settings | None = None


_index: IndexState | None = None
_jieba_dict_loaded = False
_openai_client = None


def _ensure_jieba_dict(state: IndexState) -> None:
    global _jieba_dict_loaded
    if _jieba_dict_loaded:
        return
    for name in state.wiki_terms:
        jieba.add_word(name, freq=100000)
    for doc in state.documents.values():
        for word in (doc.customer, doc.system, doc.doc_type):
            if word:
                jieba.add_word(word, freq=100000)
    _jieba_dict_loaded = True


def tokenize(text: str) -> list[str]:
    if not text:
        return []
    return [t.strip() for t in jieba.cut(text) if t.strip()]


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """按固定长度对文本切块，相邻块有重叠。"""
    if not text:
        return []
    chunks: list[str] = []
    start = 0
    text_len = len(text)
    while start < text_len:
        end = min(start + chunk_size, text_len)
        chunks.append(text[start:end])
        if end == text_len:
            break
        start = end - overlap
        if start < 0:
            start = 0
        if start <= 0 and end >= text_len:
            break
    return chunks


def parse_doc_id(doc_id: str) -> tuple[str, str, str, str] | None:
    parts = doc_id.split("_")
    if len(parts) < 4:
        return None
    date = parts[-1]
    if not DATE_PATTERN.match(date):
        return None
    doc_type = parts[-2]
    customer = parts[0]
    system = "_".join(parts[1:-2])
    return customer, system, doc_type, date


def extract_wikilinks(content: str) -> list[str]:
    seen: set[str] = set()
    links: list[str] = []
    for match in WIKILINK_PATTERN.finditer(content):
        name = match.group(1).strip()
        if name and name not in seen:
            seen.add(name)
            links.append(name)
    return links


def _wikilink_to_plain(match: re.Match[str]) -> str:
    return match.group(1).strip()


def strip_title_wikilinks(title: str) -> str:
    return WIKILINK_PATTERN.sub(_wikilink_to_plain, title).strip()


def build_body_plain(content: str, title_line: str | None) -> str:
    text = content
    if title_line is not None:
        text = text.replace(title_line, "", 1)
    text = CODE_BLOCK_PATTERN.sub(" ", text)
    text = WIKILINK_PATTERN.sub(_wikilink_to_plain, text)
    text = HTML_TAG_PATTERN.sub(" ", text)
    text = re.sub(r"^\s*\|?[\s\-:|]+\|?\s*$", " ", text, flags=re.MULTILINE)
    text = re.sub(r"#{1,6}\s*", " ", text)
    text = re.sub(r"[*_`~\[\]()]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def parse_raw_file(path: Path) -> RawDocument | None:
    doc_id = path.stem
    meta = parse_doc_id(doc_id)
    if meta is None:
        logger.warning("跳过非法文件名: %s", path.name)
        return None
    customer, system, doc_type, date = meta
    try:
        content = path.read_text(encoding="utf-8")
    except OSError as exc:
        logger.error("读取失败 %s: %s", path, exc)
        return None

    title = doc_id
    title_line: str | None = None
    for line in content.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            title_line = line
            title = strip_title_wikilinks(stripped.lstrip("#").strip())
            break

    body_plain = build_body_plain(content, title_line)
    wikilinks = extract_wikilinks(content)
    rel_path = f"Raw/{path.name}"

    return RawDocument(
        doc_id=doc_id,
        path=rel_path,
        customer=customer,
        system=system,
        doc_type=doc_type,
        date=date,
        title=title,
        body_plain=body_plain,
        wikilinks=wikilinks,
        raw_content=content,
    )


def load_wiki_term(path: Path, kind: Literal["concept", "entity"]) -> WikiTerm:
    name = path.stem
    frequency = 0
    try:
        text = path.read_text(encoding="utf-8")
        m = FREQUENCY_PATTERN.search(text)
        if m:
            frequency = int(m.group(1))
    except OSError as exc:
        logger.error("读取 Wiki 失败 %s: %s", path, exc)
    rel = f"Wiki/{kind}/{path.name}"
    return WikiTerm(name=name, kind=kind, frequency=frequency, path=rel)


def get_document(doc_id: str) -> RawDocument | None:
    if _index is None:
        build_index()
    assert _index is not None
    return _index.documents.get(doc_id)


def get_document_content(doc_id: str) -> str | None:
    doc = get_document(doc_id)
    if doc is None:
        return None
    return doc.raw_content


def list_wiki_term_names() -> set[str]:
    if _index is None:
        build_index()
    assert _index is not None
    return set(_index.wiki_terms.keys())


def _keyword_index_path(settings: Settings) -> Path:
    return settings.embedding_cache_dir / "keyword_index.pkl"


def _vector_index_path(settings: Settings) -> Path:
    safe = settings.embedding_model.replace("/", "_").replace("-", "_").replace(".", "_")
    return settings.embedding_cache_dir / f"vector_index_{safe}.npz"


def _save_keyword_index(
    settings: Settings,
    chunk_ids_ordered: list[str],
    chunks: dict[str, DocumentChunk],
    corpus: list[list[str]],
) -> None:
    path = _keyword_index_path(settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "chunk_ids_ordered": chunk_ids_ordered,
        "chunks": [
            {
                "chunk_id": c.chunk_id,
                "doc_id": c.doc_id,
                "index": c.index,
                "text": c.text,
            }
            for c in chunks.values()
        ],
        "corpus": corpus,
    }
    with open(path, "wb") as f:
        pickle.dump(data, f)
    logger.info("关键词索引已保存到 %s", path)


def _load_keyword_index(
    settings: Settings,
    expected_chunk_ids: set[str],
) -> tuple[list[str], dict[str, DocumentChunk], list[list[str]], BM25Okapi] | None:
    path = _keyword_index_path(settings)
    if not path.exists():
        return None
    try:
        with open(path, "rb") as f:
            data = pickle.load(f)
        loaded_chunk_ids = set(data["chunk_ids_ordered"])
        if loaded_chunk_ids != expected_chunk_ids:
            logger.info("关键词索引 chunk 集合不一致，需要重建")
            return None
        chunk_ids_ordered = data["chunk_ids_ordered"]
        chunks = {
            c["chunk_id"]: DocumentChunk(
                chunk_id=c["chunk_id"],
                doc_id=c["doc_id"],
                index=c["index"],
                text=c["text"],
            )
            for c in data["chunks"]
        }
        corpus = data["corpus"]
        bm25 = BM25Okapi(corpus) if corpus else None
        logger.info("关键词索引已从 %s 加载，共 %d 个 chunk", path, len(chunk_ids_ordered))
        return chunk_ids_ordered, chunks, corpus, bm25
    except Exception as exc:
        logger.warning("加载关键词索引失败: %s，将重建", exc)
        return None


def _build_chunks(state: IndexState) -> tuple[list[str], dict[str, DocumentChunk], list[list[str]]]:
    """为所有文档构建 chunk，返回 (chunk_ids_ordered, chunks, corpus)。"""
    chunk_ids_ordered: list[str] = []
    chunks: dict[str, DocumentChunk] = {}
    corpus: list[list[str]] = []
    for doc_id in sorted(state.documents.keys()):
        doc = state.documents[doc_id]
        doc_text = "\n".join(
            [doc.title, doc.body_plain, doc.customer, doc.system, doc.doc_type]
        )
        texts = chunk_text(doc_text, CHUNK_SIZE, CHUNK_OVERLAP)
        for idx, text in enumerate(texts):
            chunk_id = f"{doc_id}#chunk_{idx}"
            chunk = DocumentChunk(chunk_id=chunk_id, doc_id=doc_id, index=idx, text=text)
            chunk_ids_ordered.append(chunk_id)
            chunks[chunk_id] = chunk
            corpus.append(tokenize(text))
    return chunk_ids_ordered, chunks, corpus


def build_index(
    *,
    force: bool = False,
    build_embeddings: bool = True,
) -> None:
    """扫描 Raw/ 与 Wiki，构建内存索引（含可选向量）。"""
    global _index, _jieba_dict_loaded, _openai_client

    if _index is not None and not force:
        return

    if force:
        _jieba_dict_loaded = False
        _openai_client = None

    settings = load_settings()
    state = IndexState(settings=settings)

    for path in sorted(WIKI_CONCEPT_DIR.glob("*.md")):
        term = load_wiki_term(path, "concept")
        state.wiki_terms[term.name] = term

    for path in sorted(WIKI_ENTITY_DIR.glob("*.md")):
        name = path.stem
        if name in state.wiki_terms:
            logger.warning("concept/entity 同名，保留 concept: %s", name)
            continue
        term = load_wiki_term(path, "entity")
        state.wiki_terms[term.name] = term

    for path in sorted(RAW_DIR.glob("*.md")):
        doc = parse_raw_file(path)
        if doc is None:
            continue
        state.documents[doc.doc_id] = doc
        for link in doc.wikilinks:
            if link not in state.inverted_wikilink:
                state.inverted_wikilink[link] = set()
            state.inverted_wikilink[link].add(doc.doc_id)

    _ensure_jieba_dict(state)

    # 先基于当前文档生成 chunk 集合（轻量，仅文本拆分）
    chunk_ids_ordered, chunks, corpus = _build_chunks(state)
    expected_chunk_ids = set(chunk_ids_ordered)

    # 尝试加载已持久化的关键词索引
    keyword_loaded = None if force else _load_keyword_index(settings, expected_chunk_ids)
    if keyword_loaded is not None:
        state.chunk_ids_ordered, state.chunks, _, state.chunk_bm25 = keyword_loaded
    else:
        state.chunk_ids_ordered = chunk_ids_ordered
        state.chunks = chunks
        state.chunk_bm25 = BM25Okapi(corpus) if corpus else None
        _save_keyword_index(settings, state.chunk_ids_ordered, state.chunks, corpus)

    # 构建块级向量索引（优先从文件加载，否则重建并持久化）
    if build_embeddings and settings.openai_api_key and settings.openai_base_url:
        chunk_inputs = {cid: chunks[cid].text for cid in chunk_ids_ordered}
        vector_loaded = load_or_build_chunk_embeddings(
            settings,
            chunk_ids_ordered,
            chunk_inputs,
            force=force,
        )
        if vector_loaded is not None:
            state.chunk_embeddings = vector_loaded
            state.embedding_model = settings.embedding_model
    elif build_embeddings:
        logger.warning("未配置 OPENAI_API_KEY/BASE_URL，跳过向量索引")

    _index = state


def get_index_stats() -> dict:
    if _index is None:
        build_index(build_embeddings=False)
    assert _index is not None
    concept_count = sum(1 for t in _index.wiki_terms.values() if t.kind == "concept")
    entity_count = sum(1 for t in _index.wiki_terms.values() if t.kind == "entity")
    return {
        "document_count": len(_index.documents),
        "chunk_count": len(_index.chunks),
        "concept_count": concept_count,
        "entity_count": entity_count,
        "wikilink_term_count": len(_index.inverted_wikilink),
        "embedding_model": _index.embedding_model,
        "embeddings_count": len(_index.chunk_embeddings),
        "embeddings_cached": len(_index.chunk_embeddings) > 0,
    }


def _match_wiki_terms(raw: str, tokens: list[str], wiki_terms: dict[str, WikiTerm]) -> list[WikiTerm]:
    matched: dict[str, WikiTerm] = {}
    candidates = [raw] + tokens
    for cand in candidates:
        if cand in wiki_terms:
            matched[cand] = wiki_terms[cand]
    for name, term in wiki_terms.items():
        if len(name) >= 2 and name in raw:
            matched[name] = term
    return list(matched.values())


def _match_orphan_tokens(
    tokens: list[str],
    wiki_terms: dict[str, WikiTerm],
    inverted_wikilink: dict[str, set[str]],
) -> list[str]:
    orphans: list[str] = []
    for token in tokens:
        if len(token) < 2:
            continue
        if token in wiki_terms:
            continue
        if token in inverted_wikilink:
            orphans.append(token)
    return orphans


_STOPWORDS: set[str] = set()


def _load_stopwords() -> set[str]:
    global _STOPWORDS
    if _STOPWORDS:
        return _STOPWORDS
    # 基础中文停用词 + 常见疑问词/虚词
    _STOPWORDS = {
        "的", "了", "在", "是", "我", "有", "和", "就", "不", "人", "都", "一", "一个", "上", "也",
        "很", "到", "说", "要", "去", "你", "会", "着", "没有", "看", "好", "自己", "这", "那",
        "如何", "什么", "怎么", "为什么", "吗", "呢", "吧", "啊", "哦", "嗯", "请问", "能否",
        "可以", "请", "一下", "一下", "结果", "情况", "怎样", "多少", "谁", "哪", "哪个",
        "哪些", "哪里", "何时", "什么时候", "现在", "目前", "最近", "关于", "对于", "根据",
        "基于", "以及", "及其", "与", "及", "或", "还是", "或者", "并且", "而且", "但是",
        "不过", "只是", "由于", "因为", "所以", "因此", "如果", "那么", "虽然", "尽管",
        "即使", "无论", "不管", "只要", "只有", "除非", "除了", "之外", "以内", "以上",
        "以下", "之前", "之后", "之间", "之中", "之内", "为", "被", "把", "让", "给",
        "对", "向", "从", "由", "自", "至", "于", "以", "按照", "依照", "通过", "经过",
        "随着", "为了", "为着", "作为", "当作", "成为", "变得", "显得", "看起来",
    }
    return _STOPWORDS


def extract_keywords(raw: str, tokens: list[str]) -> list[str]:
    """从原始查询中提取有效关键词（去停用词、去单字、保留 Wiki 词条）。"""
    stopwords = _load_stopwords()
    keywords: list[str] = []
    seen: set[str] = set()

    # 1. 优先保留 Wiki 词条（整句子串匹配）
    assert _index is not None
    for name in _index.wiki_terms:
        if len(name) >= 2 and name in raw and name not in seen:
            seen.add(name)
            keywords.append(name)

    # 2. 从 tokens 中筛选有效词
    for t in tokens:
        if len(t) < 2:
            continue
        if t in stopwords:
            continue
        if t not in seen:
            seen.add(t)
            keywords.append(t)

    # 3. 整句中可能存在的未分词专有名词（仅对连续中文做 3-6 字滑动窗口，
    #    且只保留在文档语料中出现过的词，避免无意义组合）
    assert _index is not None
    if _index.chunk_bm25 is not None:
        # 从 BM25 的 idf 词典中提取高频词作为候选
        vocab = set(_index.chunk_bm25.idf.keys()) if hasattr(_index.chunk_bm25, 'idf') else set()
    else:
        vocab = set()

    chinese_segments = re.findall(r"[\u4e00-\u9fa5]{3,}", raw)
    for seg in chinese_segments:
        for length in range(min(6, len(seg)), 2, -1):
            for i in range(len(seg) - length + 1):
                window = seg[i:i + length]
                if window in seen:
                    continue
                if window in stopwords:
                    continue
                # 只有存在于 BM25 词典中的滑动窗口才保留（有实际文档支撑）
                if vocab and window not in vocab:
                    continue
                seen.add(window)
                keywords.append(window)

    return keywords


def prepare_query(query: str) -> QueryContext | None:
    raw = query.strip()
    if not raw:
        return None
    tokens = tokenize(raw)
    keywords = extract_keywords(raw, tokens)
    assert _index is not None
    wiki_matched = _match_wiki_terms(raw, tokens, _index.wiki_terms)
    orphans = _match_orphan_tokens(tokens, _index.wiki_terms, _index.inverted_wikilink)
    return QueryContext(raw=raw, tokens=tokens, keywords=keywords, wiki_terms=wiki_matched, orphan_tokens=orphans)


def _score_graph(doc: RawDocument, ctx: QueryContext) -> tuple[float, list[str]]:
    reasons: list[str] = []
    raw_score = 0.0
    link_set = set(doc.wikilinks)

    for term in ctx.wiki_terms:
        if term.name in link_set:
            idf_factor = 1.0 / (1.0 + math.log1p(term.frequency))
            raw_score += 1.0 * idf_factor
            reasons.append(f"graph:wikilink={term.name}")

    for token in ctx.orphan_tokens:
        if token in link_set:
            raw_score += 0.5
            reasons.append(f"graph:orphan_link={token}")

    denom = max(1, len(ctx.wiki_terms) + len(ctx.orphan_tokens))
    normalized = min(1.0, raw_score / denom) if raw_score > 0 else 0.0
    return normalized, reasons


def _compute_bm25_normalized(ctx: QueryContext) -> dict[str, float]:
    """基于 chunk 级 BM25 打分，返回 chunk_id -> score。"""
    assert _index is not None
    if _index.chunk_bm25 is None or not _index.chunk_ids_ordered:
        return {}

    query_tokens = ctx.keywords if ctx.keywords else tokenize(ctx.raw)
    if not query_tokens:
        return {}

    scores = _index.chunk_bm25.get_scores(query_tokens)
    if len(scores) == 0:
        return {}

    min_s = float(min(scores))
    max_s = float(max(scores))
    result: dict[str, float] = {}
    for idx, chunk_id in enumerate(_index.chunk_ids_ordered):
        raw = float(scores[idx])
        if max_s > min_s:
            norm = (raw - min_s) / (max_s - min_s)
        else:
            norm = 0.0
        if norm > 0:
            result[chunk_id] = norm
    return result


def _compute_vector_normalized(
    ctx: QueryContext,
    settings: Settings,
) -> dict[str, float]:
    """基于 chunk 级向量打分，返回 chunk_id -> score。"""
    assert _index is not None
    if not _index.chunk_embeddings:
        return {}

    global _openai_client
    from embedding import _create_client

    if _openai_client is None:
        _openai_client = _create_client(settings)

    vector_query = " ".join(ctx.keywords) if ctx.keywords else ctx.raw
    try:
        query_vec = embed_query(_openai_client, settings, vector_query)
    except Exception as exc:
        logger.warning("向量查询 embedding 失败，已降级为仅关键词+实体检索: %s", exc)
        return {}
    return cosine_scores(query_vec, _index.chunk_embeddings, _index.chunk_ids_ordered)


def _content_preview(chunk: DocumentChunk, snippet: str) -> str:
    text = chunk.text
    if len(text) > PREVIEW_MAX_LEN:
        return text[:PREVIEW_MAX_LEN] + "..."
    return text


def _make_snippet(
    chunk: DocumentChunk,
    doc: RawDocument,
    ctx: QueryContext,
    graph_reasons: list[str],
    has_keyword: bool,
) -> str:
    """基于 chunk 文本生成摘要，必要时回退到文档级 wikilink 定位。"""
    body = chunk.text
    max_len = 200

    if has_keyword:
        for token in ctx.tokens:
            if len(token) < 2:
                continue
            pos = body.find(token)
            if pos >= 0:
                start = max(0, pos - 100)
                end = min(len(body), pos + len(token) + 100)
                snippet = body[start:end]
                if start > 0:
                    snippet = "..." + snippet
                if end < len(body):
                    snippet = snippet + "..."
                return snippet[:max_len]

    if graph_reasons:
        for term in ctx.wiki_terms:
            marker = f"[[{term.name}]]"
            pos = doc.raw_content.find(marker)
            if pos >= 0:
                segment = doc.raw_content[pos : pos + max_len]
                segment = WIKILINK_PATTERN.sub(_wikilink_to_plain, segment)
                segment = re.sub(r"\s+", " ", segment).strip()
                return segment[:max_len]

    for kw in ctx.keywords:
        pos = body.find(kw)
        if pos >= 0:
            start = max(0, pos - 100)
            end = min(len(body), pos + len(kw) + 100)
            snippet = body[start:end]
            if start > 0:
                snippet = "..." + snippet
            if end < len(body):
                snippet = snippet + "..."
            return snippet[:max_len]

    return body[:max_len].strip()


def _search_keyword_results(
    ctx: QueryContext,
    bm25_norm: dict[str, float],
    top_k: int,
) -> list[SearchResult]:
    """关键词通道：基于 chunk 级 BM25 取 top_k。"""
    assert _index is not None
    sorted_chunks = sorted(bm25_norm.items(), key=lambda x: x[1], reverse=True)[:top_k]
    results: list[SearchResult] = []
    for chunk_id, score in sorted_chunks:
        if score <= 0:
            continue
        chunk = _index.chunks.get(chunk_id)
        if chunk is None:
            continue
        doc = _index.documents.get(chunk.doc_id)
        if doc is None:
            continue
        snippet = _make_snippet(chunk, doc, ctx, [], True)
        results.append(
            SearchResult(
                doc_id=chunk.doc_id,
                chunk_id=chunk_id,
                chunk_index=chunk.index,
                path=doc.path,
                title=doc.title,
                score=score,
                snippet=snippet,
                match_reasons=["keyword:bm25"],
                customer=doc.customer,
                system=doc.system,
                doc_type=doc.doc_type,
                date=doc.date,
                similarity_percent=min(100.0, round(score * 100, 1)),
                content_preview=_content_preview(chunk, snippet),
            )
        )
    return results


def _search_vector_results(
    ctx: QueryContext,
    vector_norm: dict[str, float],
    top_k: int,
) -> list[SearchResult]:
    """向量通道：基于 chunk 级向量相似度取 top_k。"""
    assert _index is not None
    sorted_chunks = sorted(vector_norm.items(), key=lambda x: x[1], reverse=True)[:top_k]
    results: list[SearchResult] = []
    for chunk_id, score in sorted_chunks:
        if score <= 0:
            continue
        chunk = _index.chunks.get(chunk_id)
        if chunk is None:
            continue
        doc = _index.documents.get(chunk.doc_id)
        if doc is None:
            continue
        snippet = _make_snippet(chunk, doc, ctx, [], False)
        results.append(
            SearchResult(
                doc_id=chunk.doc_id,
                chunk_id=chunk_id,
                chunk_index=chunk.index,
                path=doc.path,
                title=doc.title,
                score=score,
                snippet=snippet,
                match_reasons=["vector:cosine"],
                customer=doc.customer,
                system=doc.system,
                doc_type=doc.doc_type,
                date=doc.date,
                similarity_percent=min(100.0, round(score * 100, 1)),
                content_preview=_content_preview(chunk, snippet),
            )
        )
    return results


def _search_entity_results(
    ctx: QueryContext,
    doc_graph_scores: dict[str, tuple[float, list[str]]],
    top_k: int,
) -> list[SearchResult]:
    """实体/图谱通道：基于文档级 Wiki 链接命中取 top_k，返回整篇原始文档。"""
    assert _index is not None
    nonzero = [(doc_id, score, reasons) for doc_id, (score, reasons) in doc_graph_scores.items() if score > 0]
    if not nonzero:
        return []

    # 以 0 为最小值做 min-max 归一化：避免所有非零 raw score 相等时被压成 0
    max_score = max(score for score, _ in doc_graph_scores.values())
    min_score = 0.0

    sorted_docs = sorted(nonzero, key=lambda x: x[1], reverse=True)[:top_k]

    results: list[SearchResult] = []
    for doc_id, raw_score, graph_reasons in sorted_docs:
        doc = _index.documents.get(doc_id)
        if doc is None:
            continue

        if max_score > min_score:
            score = min(1.0, (raw_score - min_score) / (max_score - min_score) * ENTITY_SCORE_BOOST)
        else:
            score = 0.0

        raw = doc.raw_content
        preview = raw
        if len(preview) > PREVIEW_MAX_LEN:
            preview = preview[:PREVIEW_MAX_LEN] + "..."

        results.append(
            SearchResult(
                doc_id=doc_id,
                chunk_id=doc_id,
                chunk_index=-1,
                path=doc.path,
                title=doc.title,
                score=score,
                snippet=raw[:200],
                match_reasons=list(dict.fromkeys(graph_reasons)),
                customer=doc.customer,
                system=doc.system,
                doc_type=doc.doc_type,
                date=doc.date,
                similarity_percent=min(100.0, round(score * 100, 1)),
                content_preview=preview,
            )
        )
    return results


def search(
    query: str,
    *,
    top_k: int = 10,
    min_score: float = 0.0,
    use_vector: bool = True,
) -> list[SearchResult]:
    """根据 query 检索 Raw 文档，按 score 降序返回。"""
    if top_k <= 0:
        return []

    raw_q = query.strip()
    if not raw_q:
        return []

    if _index is None:
        build_index()
    assert _index is not None

    settings = _index.settings or load_settings()

    ctx = prepare_query(raw_q)
    if ctx is None:
        return []

    bm25_norm = _compute_bm25_normalized(ctx)
    vector_norm: dict[str, float] = {}
    if use_vector and _index.chunk_embeddings:
        vector_norm = _compute_vector_normalized(ctx, settings)

    # 预计算每篇文档的图谱得分
    doc_graph_scores: dict[str, tuple[float, list[str]]] = {
        doc_id: _score_graph(doc, ctx)
        for doc_id, doc in _index.documents.items()
    }

    # 三种检索方式分别取 top_k，再合并排序
    keyword_results = _search_keyword_results(ctx, bm25_norm, top_k)
    vector_results = _search_vector_results(ctx, vector_norm, top_k)
    entity_results = _search_entity_results(ctx, doc_graph_scores, min(top_k, ENTITY_MAX_RESULTS))

    # 合并去重：同一 chunk/doc 在多个通道中出现时，谁分高算谁命中，只保留高分通道的命中原因
    merged: dict[str, SearchResult] = {}
    for r in keyword_results + vector_results + entity_results:
        existing = merged.get(r.chunk_id)
        if existing is None or r.score > existing.score:
            merged[r.chunk_id] = r

    results = list(merged.values())
    # 排序：分数高的在前；同分情况下文档级（实体）结果优先于 chunk 级
    results.sort(key=lambda r: (-r.score, 0 if r.chunk_index == -1 else 1))
    filtered = [r for r in results if r.score >= min_score]
    return filtered[:top_k]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    build_index()
    print(get_index_stats())
    for q in [
        "碧桂园 财务共享 人员",
        "云原生 技术架构",
        "不存在的关键词xyz",
        "浦发银行 财务共享中心",
    ]:
        print(f"\n=== 查询: {q} ===")
        hits = search(q, top_k=3, use_vector=False)
        for h in hits:
            level = "文档" if h.chunk_index == -1 else f"块#{h.chunk_index}"
            print(f"  {h.similarity_percent}%  {h.doc_id}  [{level}]")
            print(f"    reasons: {h.match_reasons}")
