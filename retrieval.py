# -*- coding: utf-8 -*-
"""LLM Wiki 文档检索：BM25 关键词 + Wiki 图谱 + 向量。"""

from __future__ import annotations

import logging
import math
import re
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
    embedding_input,
    load_or_build_embeddings,
)

jieba.setLogLevel(logging.WARNING)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DIR = PROJECT_ROOT / "Raw"
WIKI_CONCEPT_DIR = PROJECT_ROOT / "Wiki" / "concept"
WIKI_ENTITY_DIR = PROJECT_ROOT / "Wiki" / "entity"

PREVIEW_MAX_LEN = 1200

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
class SearchResult:
    doc_id: str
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
    bm25: BM25Okapi | None = None
    doc_ids_ordered: list[str] = field(default_factory=list)
    doc_embeddings: dict[str, np.ndarray] = field(default_factory=dict)
    embedding_model: str | None = None
    settings: Settings | None = None


_index: IndexState | None = None
_jieba_dict_loaded = False
_openai_client = None


def _get_weights(settings: Settings | None) -> tuple[float, float, float]:
    if settings is None:
        settings = load_settings()
    return settings.weight_bm25, settings.weight_graph, settings.weight_vector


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

    corpus: list[list[str]] = []
    state.doc_ids_ordered = list(state.documents.keys())
    for doc_id in state.doc_ids_ordered:
        doc = state.documents[doc_id]
        combined = " ".join(
            [doc.title, doc.body_plain, doc.customer, doc.system, doc.doc_type]
        )
        corpus.append(tokenize(combined))

    state.bm25 = BM25Okapi(corpus) if corpus else None

    if build_embeddings and settings.openai_api_key and settings.openai_base_url:
        doc_inputs = {
            d: embedding_input(
                state.documents[d].customer,
                state.documents[d].system,
                state.documents[d].doc_type,
                state.documents[d].title,
                state.documents[d].body_plain,
                settings.max_embedding_chars,
            )
            for d in state.doc_ids_ordered
        }
        state.doc_embeddings = load_or_build_embeddings(
            settings,
            state.doc_ids_ordered,
            doc_inputs,
            force=force,
        )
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
        "concept_count": concept_count,
        "entity_count": entity_count,
        "wikilink_term_count": len(_index.inverted_wikilink),
        "embedding_model": _index.embedding_model,
        "embeddings_count": len(_index.doc_embeddings),
        "embeddings_cached": len(_index.doc_embeddings) > 0,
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
    if _index.bm25 is not None:
        # 从 BM25 的 idf 词典中提取高频词作为候选
        vocab = set(_index.bm25.idf.keys()) if hasattr(_index.bm25, 'idf') else set()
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
    assert _index is not None
    if _index.bm25 is None or not _index.doc_ids_ordered:
        return {}

    # 使用提取的关键词进行 BM25 检索，而非原始整句
    query_tokens = ctx.keywords if ctx.keywords else tokenize(ctx.raw)
    if not query_tokens:
        return {}

    scores = _index.bm25.get_scores(query_tokens)
    if len(scores) == 0:
        return {}

    min_s = float(min(scores))
    max_s = float(max(scores))
    result: dict[str, float] = {}
    for idx, doc_id in enumerate(_index.doc_ids_ordered):
        raw = float(scores[idx])
        if max_s > min_s:
            norm = (raw - min_s) / (max_s - min_s)
        else:
            norm = 0.0
        if norm > 0:
            result[doc_id] = norm
    return result


def _compute_vector_normalized(
    ctx: QueryContext,
    settings: Settings,
) -> dict[str, float]:
    assert _index is not None
    if not _index.doc_embeddings:
        return {}

    global _openai_client
    from embedding import _create_client

    if _openai_client is None:
        _openai_client = _create_client(settings)

    # 使用关键词拼接作为向量查询输入，过滤掉停用词和虚词
    vector_query = " ".join(ctx.keywords) if ctx.keywords else ctx.raw
    query_vec = embed_query(_openai_client, settings, vector_query)
    return cosine_scores(query_vec, _index.doc_embeddings, _index.doc_ids_ordered)


def _content_preview(doc: RawDocument, snippet: str) -> str:
    if doc.raw_content:
        preview = doc.raw_content[:PREVIEW_MAX_LEN]
        if len(doc.raw_content) > PREVIEW_MAX_LEN:
            preview += "..."
        return preview
    return snippet


def _make_snippet(
    doc: RawDocument,
    ctx: QueryContext,
    graph_reasons: list[str],
    has_keyword: bool,
) -> str:
    body = doc.body_plain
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

    # 优先用关键词定位摘要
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

    combined = (doc.title + " " + body)[:max_len]
    return combined.strip()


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
    w_bm25, w_graph, w_vector = _get_weights(settings)

    ctx = prepare_query(raw_q)
    if ctx is None:
        return []

    bm25_norm = _compute_bm25_normalized(ctx)
    vector_norm: dict[str, float] = {}
    if use_vector and _index.doc_embeddings:
        vector_norm = _compute_vector_normalized(ctx, settings)

    results: list[SearchResult] = []

    for doc_id, doc in _index.documents.items():
        score_graph, graph_reasons = _score_graph(doc, ctx)
        score_bm25 = bm25_norm.get(doc_id, 0.0)
        score_vector = vector_norm.get(doc_id, 0.0)

        final_score = (
            w_bm25 * score_bm25
            + w_graph * score_graph
            + w_vector * score_vector
        )

        if final_score <= 0:
            continue

        reasons: list[str] = []
        if score_bm25 > 0:
            reasons.append("keyword:bm25")
        reasons.extend(graph_reasons)
        if score_vector > 0:
            reasons.append("vector:cosine")
        reasons = list(dict.fromkeys(reasons))

        has_keyword = score_bm25 > 0
        snippet = _make_snippet(doc, ctx, graph_reasons, has_keyword)

        results.append(
            SearchResult(
                doc_id=doc_id,
                path=doc.path,
                title=doc.title,
                score=final_score,
                snippet=snippet,
                match_reasons=reasons,
                customer=doc.customer,
                system=doc.system,
                doc_type=doc.doc_type,
                date=doc.date,
                similarity_percent=round(final_score * 100, 1),
                content_preview=_content_preview(doc, snippet),
            )
        )

    vector_min = settings.vector_min_score
    if not ctx.wiki_terms and not ctx.orphan_tokens:
        results = [
            r
            for r in results
            if any(reason.startswith("graph:") for reason in r.match_reasons)
            or (
                "vector:cosine" in r.match_reasons
                and r.score >= vector_min
            )
        ]

    results.sort(key=lambda r: r.score, reverse=True)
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
            print(f"  {h.similarity_percent}%  {h.doc_id}")
            print(f"    reasons: {h.match_reasons}")
