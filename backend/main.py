# -*- coding: utf-8 -*-
"""知识库问答 REST API。"""

from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from pathlib import Path

import json

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.schemas import (
    DocumentResponse,
    HealthResponse,
    RagRequest,
    RagResponse,
    SearchRequest,
    SearchResponse,
    SearchResultItem,
    SuggestionsResponse,
)
import retrieval
from config import load_settings
from openai import OpenAI

SUGGESTIONS = [
    "国家电网AI质检验收结果",
    "中化集团AI质检需求",
    "中国中车ERP技术架构",
    "碧桂园财务共享人员",
    "浦发银行财务共享中心",
]


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = load_settings()
    has_embed = bool(settings.openai_api_key and settings.openai_base_url)
    retrieval.build_index(build_embeddings=has_embed)
    yield


app = FastAPI(title="星辰数智知识库问答", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    stats = retrieval.get_index_stats()
    return HealthResponse(status="ok", indexed=stats["document_count"] > 0, stats=stats)


@app.get("/api/suggestions", response_model=SuggestionsResponse)
def suggestions() -> SuggestionsResponse:
    return SuggestionsResponse(suggestions=SUGGESTIONS)


@app.post("/api/search", response_model=SearchResponse)
def search_api(body: SearchRequest) -> SearchResponse:
    query = body.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="query 不能为空")

    hits = retrieval.search(
        query,
        top_k=body.top_k,
        min_score=body.min_score,
        use_vector=body.use_vector,
    )
    results = [
        SearchResultItem(
            doc_id=h.doc_id,
            chunk_id=h.chunk_id,
            chunk_index=h.chunk_index,
            path=h.path,
            title=h.title,
            customer=h.customer,
            system=h.system,
            doc_type=h.doc_type,
            date=h.date,
            score=round(h.score, 4),
            similarity_percent=h.similarity_percent,
            snippet=h.snippet,
            content_preview=h.content_preview,
            match_reasons=h.match_reasons,
        )
        for h in hits
    ]
    return SearchResponse(query=query, total=len(results), results=results)


@app.get("/api/documents/{doc_id:path}", response_model=DocumentResponse)
def get_document(doc_id: str) -> DocumentResponse:
    doc = retrieval.get_document(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="文档不存在")
    return DocumentResponse(doc_id=doc_id, path=doc.path, content=doc.raw_content)


@app.get("/api/wiki/terms")
def wiki_terms() -> dict:
    return {"terms": sorted(retrieval.list_wiki_term_names())}


def _build_rag_prompt(query: str, results: list[SearchResultItem]) -> str:
    lines: list[str] = []
    lines.append("你是企业知识库助手，请严格根据以下检索到的文档片段回答用户问题。")
    lines.append("")
    lines.append(f"用户问题：{query}")
    lines.append("")
    lines.append("检索到的相关文档：")
    lines.append("-" * 40)
    for idx, item in enumerate(results, 1):
        lines.append(f"\n【文档 {idx}】{item.doc_id}")
        lines.append(f"标题：{item.title}")
        lines.append(f"客户：{item.customer} | 系统：{item.system} | 类型：{item.doc_type} | 日期：{item.date}")
        preview = item.content_preview or item.snippet
        if preview:
            lines.append(f"内容片段：\n{preview}")
        lines.append(f"命中原因：{', '.join(item.match_reasons)}")
        lines.append("")
    lines.append("-" * 40)
    lines.append("")
    lines.append("请基于以上文档内容，用中文回答用户问题。要求：")
    lines.append("1. 如果文档中有明确答案，请直接引用或总结；")
    lines.append("2. 如果文档中没有相关信息，请明确说明\"根据现有文档无法找到相关信息\"；")
    lines.append("3. 回答简洁、专业，不要编造文档中没有的信息。")
    return "\n".join(lines)


@app.post("/api/rag", response_model=RagResponse)
def rag_api(body: RagRequest) -> RagResponse:
    query = body.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="query 不能为空")

    hits = retrieval.search(
        query,
        top_k=body.top_k,
        min_score=0.0,
        use_vector=body.use_vector,
    )
    results = [
        SearchResultItem(
            doc_id=h.doc_id,
            chunk_id=h.chunk_id,
            chunk_index=h.chunk_index,
            path=h.path,
            title=h.title,
            customer=h.customer,
            system=h.system,
            doc_type=h.doc_type,
            date=h.date,
            score=round(h.score, 4),
            similarity_percent=h.similarity_percent,
            snippet=h.snippet,
            content_preview=h.content_preview,
            match_reasons=h.match_reasons,
        )
        for h in hits
    ]

    prompt = _build_rag_prompt(query, results)

    settings = load_settings()
    client = OpenAI(api_key=settings.chat_api_key, base_url=settings.chat_base_url)
    try:
        resp = client.chat.completions.create(
            model=settings.chat_model,
            messages=[
                {"role": "system", "content": "你是企业知识库问答助手，擅长基于检索到的文档片段给出准确、专业的回答。"},
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
        )
        answer = resp.choices[0].message.content or ""
    except Exception as exc:
        answer = f"[LLM 调用失败] {exc}"

    return RagResponse(
        query=query,
        total=len(results),
        results=results,
        prompt=prompt,
        answer=answer,
    )


def _sse_event(data: dict) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.post("/api/rag/stream")
def rag_stream(body: RagRequest):
    query = body.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="query 不能为空")

    def event_generator():
        # 1. 检索
        hits = retrieval.search(
            query,
            top_k=body.top_k,
            min_score=0.0,
            use_vector=body.use_vector,
        )
        results = [
            SearchResultItem(
                doc_id=h.doc_id,
                chunk_id=h.chunk_id,
                chunk_index=h.chunk_index,
                path=h.path,
                title=h.title,
                customer=h.customer,
                system=h.system,
                doc_type=h.doc_type,
                date=h.date,
                score=round(h.score, 4),
                similarity_percent=h.similarity_percent,
                snippet=h.snippet,
                content_preview=h.content_preview,
                match_reasons=h.match_reasons,
            )
            for h in hits
        ]
        prompt = _build_rag_prompt(query, results)

        # 先推送检索结果 + prompt
        yield _sse_event({
            "type": "search",
            "query": query,
            "total": len(results),
            "results": [r.model_dump() for r in results],
            "prompt": prompt,
        })

        # 2. 流式调用 LLM
        settings = load_settings()
        client = OpenAI(api_key=settings.chat_api_key, base_url=settings.chat_base_url)
        yielded_delta = False
        try:
            stream = client.chat.completions.create(
                model=settings.chat_model,
                messages=[
                    {"role": "system", "content": "你是企业知识库问答助手，擅长基于检索到的文档片段给出准确、专业的回答。"},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.3,
                stream=True,
            )
            for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta.content
                if delta:
                    yielded_delta = True
                    yield _sse_event({"type": "delta", "text": delta})
        except Exception as exc:
            yield _sse_event({"type": "error", "text": f"[LLM 调用失败] {exc}"})

        if not yielded_delta:
            yield _sse_event({"type": "error", "text": "[LLM 未返回内容] 请检查模型 API 余额或 CHAT_MODEL/CHAT_BASE_URL/CHAT_API_KEY 配置。"})

        yield _sse_event({"type": "done"})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )
