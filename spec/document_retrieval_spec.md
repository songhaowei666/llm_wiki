# LLM Wiki 文档检索功能规格说明

| 属性 | 值 |
|------|-----|
| 版本 | v1.1 |
| 状态 | 已实现（含向量与 Web API） |
| 编码 | UTF-8 |
| 最后更新 | 2026-06-01 |

---

## 1. 目标与范围

### 1.1 目标

为 LLM Wiki 项目提供**离线文档检索**能力：用户输入自然语言或关键词查询，系统返回与查询最相关的 **Raw 原始文档**列表，每条结果包含路径、标题、综合得分、摘要片段及命中原因，供 Agent / RAG 等下游使用。

### 1.2 检索模式

采用 **关键词 + Wiki 图谱** 混合检索：

- **关键词**：文件名元数据匹配、正文 BM25 全文检索。
- **Wiki 图谱**：利用 `Wiki/concept/`、`Wiki/entity/` 词条与 Raw 正文中 `[[wikilink]]` 的对应关系做结构化召回。

不依赖 embedding API，可完全离线运行。

### 1.3 交付形态

单个 Python 模块 `retrieval.py`（位于项目根目录），对外暴露接收 `query` 的函数：

```python
def search(query: str, *, top_k: int = 10, min_score: float = 0.0) -> list[SearchResult]:
    ...
```

不要求 CLI、HTTP 服务；可在模块 `if __name__ == "__main__"` 中提供可选调试示例，不作为必须项。

### 1.4 数据源（当前仓库实测）

| 资源 | 路径 | 规模 | 检索角色 |
|------|------|------|----------|
| 原始文档 | `Raw/` | 104 篇 `.md` | **检索目标** |
| 概念词条 | `Wiki/concept/` | 103 个 `.md` | 图谱锚点（术语） |
| 实体词条 | `Wiki/entity/` | 125 个 `.md` | 图谱锚点（公司/产品/人员等） |
| 导航索引 | `Wiki/index.md` | 1 文件 | **不参与检索**（内容与当前 Raw 集不一致） |

**不参与扫描的目录**：`Wiki/index.md`、`.obsidian/`、`.vscode/`、计划中尚未存在的 `Wiki/source/`、`scripts/`、`output/`。

Raw 文件名约定（四段式，下划线分隔）：

```
{客户}_{系统或项目}_{文档类型}_{YYYYMMDD}.md
```

示例：`碧桂园_财务共享中心_项目人员清单_20241127.md`

当前数据集中文档类型分布（供元数据通道参考）：

| 文档类型 | 篇数 |
|----------|------|
| 技术架构设计 | 15 |
| 项目人员清单 | 12 |
| 技术方案 | 12 |
| 需求规格说明书 | 11 |
| 项目进度汇报 | 11 |
| 来往账目 | 11 |
| 项目管理计划 | 10 |
| 客户项目验收 | 10 |
| 系统测试报告 | 7 |
| 项目费用结算 | 5 |

### 1.5 非目标（v1 不做）

- 向量语义检索、LLM 重排序。
- 修改 `Raw/`、`Wiki/` 源文件。
- Obsidian 插件、Web UI。
- 同义词自动合并（如 `财务共享` 与 `财务共享中心` 视为不同词条）。

---

## 2. 系统架构

```mermaid
flowchart TB
  subgraph sources [数据源]
    Raw[Raw 104篇]
    Concept[Wiki/concept 103]
    Entity[Wiki/entity 125]
  end

  subgraph build [索引构建 build_index]
    ParseRaw[解析RawDocument]
    LoadWiki[加载WikiTerm词典]
    InvLink[wikilink倒排]
    InvText[全文分词倒排]
    BM25Prep[BM25语料矩阵]
  end

  subgraph search_flow [查询 search]
    Q[query输入]
    Tok[分词与词条识别]
    ScoreGraph[通道B 图谱分]
    ScoreText[通道C BM25分]
    Fuse[加权融合]
    Rank[排序截断]
    Out[SearchResult列表]
  end

  Raw --> ParseRaw
  Concept --> LoadWiki
  Entity --> LoadWiki
  ParseRaw --> InvLink
  ParseRaw --> InvText
  ParseRaw --> BM25Prep
  LoadWiki --> Tok

  Q --> Tok
  Tok --> ScoreGraph
  Tok --> ScoreText
  InvLink --> ScoreGraph
  LoadWiki --> ScoreGraph
  BM25Prep --> ScoreText
  ScoreGraph --> Fuse
  ScoreText --> Fuse
  Fuse --> Rank --> Out
```

---

## 3. 数据模型

### 3.1 RawDocument

表示一篇 Raw 原始文档及其解析结果。

| 字段 | 类型 | 来源 | 说明 |
|------|------|------|------|
| `doc_id` | `str` | 文件名去掉 `.md` | 唯一标识，如 `碧桂园_财务共享中心_项目人员清单_20241127` |
| `path` | `str` | `Raw/{doc_id}.md` | 相对项目根的路径 |
| `customer` | `str` | 文件名第 1 段 | 客户单位，如 `碧桂园` |
| `system` | `str` | 文件名第 2 段 | 系统/项目名称，如 `财务共享中心` |
| `doc_type` | `str` | 文件名第 3 段 | 文档类型，如 `项目人员清单` |
| `date` | `str` | 文件名第 4 段 | 8 位日期 `YYYYMMDD` |
| `title` | `str` | 首个 `#` 标题行 | 展示用标题；去掉 `[[...]]` 外壳保留可读文本 |
| `body_plain` | `str` | 正文清洗 | 去除 Markdown 标记与 wikilink 括号，保留可读汉字与数字，供全文检索 |
| `wikilinks` | `list[str]` | 正文正则提取 | 去重后的链接目标名列表 |

#### 3.1.1 文件名解析

```python
# 伪代码：解析 doc_id
parts = doc_id.split("_")
if len(parts) < 4:
    # 不符合四段式：记录 warning，跳过该文件
    return None
customer = parts[0]
date = parts[-1]          # 最后一段须为 8 位数字
doc_type = parts[-2]
system = "_".join(parts[1:-2])  # 中间段可能含下划线时合并为 system
```

若最后一段不是 `^\d{8}$`，视为格式非法，跳过并记日志。

#### 3.1.2 Wikilink 提取

Obsidian 格式支持：

- `[[词条名]]`
- `[[显示名|别名]]` — 取 **管道前** 的显示名作为链接目标（与 Obsidian 默认解析一致）
- `[[词条名#标题]]` — 取 `#` 前的词条名

正则（Python）：

```python
WIKILINK_PATTERN = re.compile(r"\[\[([^\]|#]+)(?:\|[^\]]+)?(?:#[^\]]+)?\]\]")
```

对每条匹配取 `group(1).strip()`，去重后加入 `wikilinks`。

#### 3.1.3 正文清洗（body_plain）

1. 去掉首个 `#` 标题行（已单独存为 `title`）。
2. 将 `[[...]]` 替换为内部文本（管道前段或唯一组）。
3. 去掉代码块、表格分隔符、HTML 标签、多余空白。
4. 保留中文、英文、数字及常见标点。

### 3.2 WikiTerm

表示 Wiki 中的一个概念或实体词条。

| 字段 | 类型 | 说明 |
|------|------|------|
| `name` | `str` | 词条名，等于文件名 stem（不含 `.md`） |
| `kind` | `Literal["concept", "entity"]` | 词条类型 |
| `frequency` | `int` | 从 stub 正文解析，缺省为 `0` |
| `path` | `str` | `Wiki/concept/{name}.md` 或 `Wiki/entity/{name}.md` |

Wiki stub 典型格式：

```markdown
# 碧桂园

> 实体 | 出现频次: 59
```

频次解析正则：`出现频次:\s*(\d+)`。

#### 3.2.1 词条类型判定（resolve_term）

对任意字符串 `term`（来自 query 分词、wikilink 或整句子串匹配）：

1. 若存在文件 `Wiki/concept/{term}.md` → `kind = concept`。
2. 否则若存在 `Wiki/entity/{term}.md` → `kind = entity`。
3. 否则 → `kind = orphan`（无 Wiki 页，不参与图谱扩展，仍可参与全文/文件名匹配）。

**优先级**：concept 优先于 entity（同名文件理论上不应共存；若共存以 concept 为准并记 warning）。

**v1 不做**：模糊匹配、编辑距离、同义词表。

### 3.3 SearchResult

单条检索结果，返回给调用方。

```python
from dataclasses import dataclass

@dataclass
class SearchResult:
    doc_id: str
    path: str
    title: str
    score: float
    snippet: str
    match_reasons: list[str]
```

| 字段 | 说明 |
|------|------|
| `score` | 融合后的综合分，越大越相关 |
| `snippet` | 约 200 字的命中上下文 |
| `match_reasons` | 人类可读的命中原因，如 `graph:wikilink=财务共享`、`keyword:bm25`、`vector:cosine` |

### 3.4 内存索引结构（IndexState）

模块内部维护的单例索引（首次 `search` 或显式 `build_index` 时构建）：

| 结构 | 类型 | 说明 |
|------|------|------|
| `documents` | `dict[str, RawDocument]` | `doc_id → RawDocument` |
| `wiki_terms` | `dict[str, WikiTerm]` | `name → WikiTerm` |
| `inverted_wikilink` | `dict[str, set[str]]` | 链接名 → 含该链接的 `doc_id` 集合 |
| `bm25` | `BM25Okapi` 或等价 | 以文档为单位的 BM25 模型 |
| `doc_ids_ordered` | `list[str]` | 与 BM25 语料顺序一致的 `doc_id` 列表 |

---

## 4. 索引构建（build_index）

### 4.1 接口

```python
def build_index(*, force: bool = False) -> None:
    """
    扫描 Raw/ 与 Wiki/concept/、Wiki/entity/，构建内存索引。
    force=True 时强制重建；否则已构建则跳过。
    """
```

建议在模块内使用 `_index: IndexState | None` 懒加载：首次调用 `search` 时若 `_index is None` 则自动 `build_index()`。

### 4.2 构建步骤

1. **扫描 Wiki**
   - 遍历 `Wiki/concept/*.md` → 填充 `wiki_terms[name]`，`kind=concept`。
   - 遍历 `Wiki/entity/*.md` → 若 `name` 未存在则 `kind=entity`。
   - 解析 `frequency`。

2. **扫描 Raw**
   - 遍历 `Raw/*.md`（仅 `.md` 扩展名）。
   - 按 3.1 解析 `RawDocument`；非法文件名跳过。
   - 写入 `documents[doc_id]`。

3. **构建 wikilink 倒排**
   - 对每个 `doc.wikilinks` 中的 `link`：`inverted_wikilink[link].add(doc_id)`。

4. **构建 BM25 语料**
   - 对每篇文档构造检索文本：
     ```
     tokenize(title) + tokenize(body_plain) + tokenize(customer)
     + tokenize(system) + tokenize(doc_type)
     ```
   - 使用 `rank_bm25.BM25Okapi(corpus)` 构建模型；`doc_ids_ordered[i]` 与 `corpus[i]` 一一对应。

6. **注册 jieba 用户词典**
   - 将所有 `wiki_terms` 的 `name` 以及所有 `customer`、`system`、`doc_type` 加入 jieba 词典，避免专有名词被错误切分。

### 4.3 性能目标

| 指标 | 目标 |
|------|------|
| 冷启动构建（104 篇） | < 2 秒 |
| 内存占用 | < 50 MB（估算，非硬性） |

### 4.4 未来扩展（v1 不实现）

可将 `IndexState` 序列化为 `cache/index.json`，启动时加载以缩短冷启动时间。

---

## 5. 查询处理（search）

### 5.1 对外接口

```python
def search(
    query: str,
    *,
    top_k: int = 10,
    min_score: float = 0.0,
) -> list[SearchResult]:
    """
    根据 query 检索 Raw 文档，按 score 降序返回，最多 top_k 条。
    score < min_score 的结果丢弃。
    调用前确保索引已构建（懒加载 build_index）。
    """
```

```python
def get_index_stats() -> dict:
    """
    返回调试信息，例如：
    {
        "document_count": 104,
        "concept_count": 103,
        "entity_count": 125,
        "wikilink_term_count": <倒排键数量>,
    }
    """
```

### 5.2 空查询

`query` 经 `strip()` 后为空字符串 → 返回 `[]`（不抛异常）。

### 5.3 查询预处理

```python
def prepare_query_terms(query: str) -> QueryContext:
    raw = query.strip()
    # 1. 整句作为候选（用于子串匹配文件名、Wiki 词条名）
    candidates = [raw]

    # 2. jieba 分词
    tokens = list(jieba.cut(raw))
    candidates.extend(tokens)

    # 3. 识别 Wiki 词条：对 candidates 中每个长度>=2 的子串尝试 resolve_term
    #    若 term 在 wiki_terms 中，加入 matched_wiki_terms
    #    （v1 可简化为：仅对 tokens + 滑动窗口不超过词条最大长度的子串匹配 wiki_terms 键）

    return QueryContext(
        raw=raw,
        tokens=tokens,
        wiki_terms=matched_wiki_terms,  # list[WikiTerm]
    )
```

**Wiki 词条匹配（v1 简化策略）**：

1. 若 `raw` 整句或某 `token` **等于** `wiki_terms` 中的键 → 命中。
2. 若 `raw` **包含** 某词条名作为子串（词条名长度 ≥ 2）→ 命中（用于「碧桂园 财务共享」类查询）。
3. 去重后的 `matched_wiki_terms` 用于图谱通道。

### 5.4 三路打分

对每篇 `doc_id`，分别计算 `score_graph`、`score_bm25`、`score_vector`，再融合。

#### 通道 A：图谱（score_graph）

对每个命中的 `WikiTerm term`：

```python
if doc_id in inverted_wikilink.get(term.name, set()):
    base = 1.0
    # 高频词条略降权，减轻 MySQL、项目管理 等泛词淹没
    idf_factor = 1.0 / (1.0 + math.log1p(term.frequency))
    score_graph += base * idf_factor
    reasons.append(f"graph:wikilink={term.name}")
```

若 query 的 `token` 命中 `orphan` 链接（在 `inverted_wikilink` 有 posting 但无 Wiki 页）：

```python
if token in inverted_wikilink and token not in wiki_terms:
    score_graph += 0.5
    reasons.append(f"graph:orphan_link={token}")
```

归一化：`score_graph = min(1.0, score_graph / max(1, len(matched_wiki_terms)))`。

#### 通道 B：全文 BM25（score_text）

```python
query_tokens = tokenize(raw)  # jieba 分词
scores = bm25.get_scores(query_tokens)  # 长度 = 文档数
score_text = scores[doc_index]  # 原始 BM25 分
```

对全部文档的 BM25 分做 **min-max 归一化** 到 `[0, 1]`：

```python
if max_bm25 > min_bm25:
    score_text_norm = (score_text - min_bm25) / (max_bm25 - min_bm25)
else:
    score_text_norm = 0.0
```

`match_reasons` 若 `score_text_norm > 0` 追加 `text:bm25`。

### 5.5 融合公式

模块级常量（可配置）：

```python
WEIGHT_GRAPH = 0.35
WEIGHT_BM25 = 0.35
WEIGHT_VECTOR = 0.30
```

```python
final_score = (
    WEIGHT_GRAPH * score_graph
    + WEIGHT_BM25 * score_bm25_norm
    + WEIGHT_VECTOR * score_vector_norm
)
```

仅对 `final_score > 0` 的文档进入候选集。

### 5.6 排序与截断

1. 按 `final_score` **降序**排序。
2. 丢弃 `final_score < min_score`。
3. 取前 `top_k` 条。
4. 同一 `doc_id` 只保留一条（合并 `match_reasons`）。

### 5.7 摘要生成（snippet）

优先级：

1. **全文命中**：在 `body_plain` 中找第一个命中的 query `token` 位置，取前后各约 100 字，总长 ≤ 200 字，超出用 `...` 省略。
2. **仅图谱命中**：取 `body_plain` 中第一个包含某命中 wikilink 原文 `[[term]]` 的段落；若无则取正文前 200 字。
3. **其他情况**：取 `title` + 正文前 150 字。

---

## 6. 模块结构与依赖

### 6.1 目录布局（实现阶段）

```
项目根/
├── Raw/                          # 原始文档（已存在）
├── Wiki/
│   ├── concept/                  # 概念（已存在）
│   └── entity/                   # 实体（已存在）
├── spec/
│   └── document_retrieval_spec.md  # 本文档
├── retrieval.py                  # 检索实现（待开发）
└── requirements.txt              # 依赖（待开发）
```

### 6.2 公开 API 汇总

| 函数 | 必须 | 说明 |
|------|------|------|
| `search(query, *, top_k=10, min_score=0.0)` | 是 | 主检索入口 |
| `build_index(*, force=False)` | 是 | 构建/重建索引 |
| `get_index_stats()` | 否 | 调试统计 |

### 6.3 Python 与依赖

- **Python**：3.10+（与 `.python-version` 中 `deepstudy` 环境一致）。
- **依赖**：

| 包 | 用途 |
|----|------|
| `jieba` | 中文分词 |
| `rank-bm25` | BM25 全文检索（**推荐**） |

`requirements.txt` 示例：

```
jieba>=0.42.1
rank-bm25>=0.2.2
```

安装（清华源）：

```bash
pip install jieba rank-bm25 -i https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn
```

若不便引入 `rank-bm25`，允许用 TF-IDF + 余弦相似度替代通道 C，但须在实现注释中说明偏离本 spec 默认方案。

### 6.4 项目根路径

```python
PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DIR = PROJECT_ROOT / "Raw"
WIKI_CONCEPT_DIR = PROJECT_ROOT / "Wiki" / "concept"
WIKI_ENTITY_DIR = PROJECT_ROOT / "Wiki" / "entity"
```

---

## 7. 行为示例与验收

### 7.1 用例表

| ID | 查询 | 期望 Top 结果特征 | 期望 match_reasons |
|----|------|-------------------|-------------------|
| E1 | `碧桂园 财务共享 人员` | Top-1 为 `碧桂园_财务共享中心_项目人员清单_20241127`（或同前缀最新日期） | 含 `graph:wikilink=财务共享` 或 `财务共享中心`；可能含 `keyword:bm25` |
| E2 | `云原生 技术架构` | Top-3 中多篇 `*云原生*` + `*技术架构设计*` 或 `*技术方案*`；正文曾链 `[[云原生]]` 的文档得分更高 | 含 `graph:wikilink=云原生`；可能含 `keyword:bm25` |
| E3 | `不存在的关键词xyz` | 返回 `[]`（在默认 `min_score=0.0` 下若无弱匹配则为空；建议测试时 `min_score=0.01` 过滤噪声） | 无 |
| E4 | `浦发银行 财务共享中心` | Top 结果含 `浦发银行_财务共享中心_项目人员清单_20240514` | `graph:wikilink=浦发银行` 或 `graph:wikilink=财务共享中心`；可能含 `keyword:bm25` |

### 7.2 调用示例（实现后）

```python
from retrieval import search, build_index

build_index()
results = search("碧桂园 财务共享 人员", top_k=5)
for r in results:
    print(r.score, r.doc_id, r.match_reasons)
```

### 7.3 性能验收

| 场景 | 指标 |
|------|------|
| 首次 `build_index()` | < 2s |
| 单次 `search()` | < 100ms（索引已驻内存） |

---

## 8. 错误与边界

| 场景 | 行为 |
|------|------|
| 空 query | 返回 `[]` |
| Raw 文件名非四段式 | 跳过，`logging.warning` |
| Raw 文件读失败 | 跳过，`logging.error` |
| Wiki 文件无频次行 | `frequency = 0` |
| concept/entity 同名 | concept 优先，warning |
| 查询无命中 | 返回 `[]` |
| `top_k <= 0` | 返回 `[]` |

编码：所有文件读写使用 **UTF-8**。

---

## 9. 测试与验收（实现阶段）

本 spec 不要求当前仓库包含测试代码；实现 `retrieval.py` 时应补充：

### 9.1 单元测试

- 四段式文件名解析（含 `system` 含下划线的边界样例）。
- Wikilink 正则：`[[A]]`、`[[A|B]]`、`[[A#heading]]`。
- `resolve_term`：concept 优先、orphan。
- `body_plain` 清洗后不残留 `[[`。
- 空 query 返回 `[]`。

### 9.2 集成测试

- 用例 E1～E4：断言 Top-1 / Top-3 的 `doc_id` 前缀或 `match_reasons` 关键词。
- `get_index_stats()["document_count"] == 104`（或与当前 Raw 目录实际数量一致）。

---

## 11. 向量检索（v1.1）

### 11.1 配置（`.env`）

| 变量 | 说明 |
|------|------|
| `OPENAI_API_KEY` | API 密钥 |
| `OPENAI_BASE_URL` | OpenAI 兼容接口根地址 |
| `EMBEDDING_MODEL` | 默认 `text-embedding-3-large` |
| `EMBEDDING_DIMENSIONS` | 可选维度 |
| `WEIGHT_BM25` / `WEIGHT_GRAPH` / `WEIGHT_VECTOR` | 融合权重，默认 0.35 / 0.35 / 0.30 |
| `VECTOR_MIN_SCORE` | 无 Wiki 命中时向量最低分，默认 0.35 |
| `EMBEDDING_CACHE_DIR` | 向量缓存目录，默认 `cache/` |

### 11.2 三路融合

- `keyword:bm25` — BM25 全文（语料含文件名元数据字段）
- `graph:wikilink=*` — Wiki 图谱
- `vector:cosine` — 嵌入余弦相似度（min-max 归一化）

实现见 `config.py`、`embedding.py`、`retrieval.py`。

---

## 12. Web API 与前端（v1.1）

### 12.1 后端

- 框架：FastAPI，`backend/main.py`
- 启动：`uvicorn backend.main:app --reload --port 8000`
- 接口：`GET /api/health`、`GET /api/suggestions`、`POST /api/search`、`GET /api/documents/{doc_id}`、`GET /api/wiki/terms`

### 12.2 前端

- React + TypeScript + Vite，`frontend/`
- 深色首页：搜索栏、推荐词、文档卡片（相似度、标签、`[[词条]]` 高亮）
- 开发代理：`/api` → `http://127.0.0.1:8000`

### 12.3 启动

见项目根目录 `README.md`。

---

## 10. 后续扩展（v2+）

- 同义词表：`财务共享` ↔ `财务共享中心`。
- `[[别名|主名]]` 统一归一到主名。
- LLM 生成式回答（RAG 问答段落）。
- Wiki 词条独立浏览页。
- 按 `doc_type`、`date` 范围过滤参数。

---

## 附录 A：match_reasons 约定

| 前缀 | 含义 | 示例 |
|------|------|------|
| `graph:wikilink=` | Wiki 词条对应 wikilink 命中 | `graph:wikilink=云原生` |
| `graph:orphan_link=` | 无 Wiki 页的链接命中 | `graph:orphan_link=数据建模` |
| `keyword:bm25` | BM25 全文有贡献 | `keyword:bm25` |
| `vector:cosine` | 向量相似度有贡献 | `vector:cosine` |
| `text:bm25` | （v1.0 已废弃，改用 keyword:bm25） | — |

---

## 附录 B：与 Wiki/index.md 的关系

`Wiki/index.md` 描述的是另一套「小红书 AI 帖子」知识框架（含 `Wiki/source/` 等），与当前 `Raw/` 企业项目文档集不一致。**检索实现不得依赖 index.md**，仅以 `Raw/`、`Wiki/concept/`、`Wiki/entity/` 为准。

---

*文档结束*
