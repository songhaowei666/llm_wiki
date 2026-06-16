# 知识库问答

基于 Raw 项目文档与 Wiki 实体/概念图谱的混合检索系统，React 前端 + FastAPI 后端。

支持三种检索通道：

- **BM25 关键词检索**（chunk 级）
- **Wiki 实体/图谱检索**（文档级）
- **向量语义检索**（chunk 级）

三种通道分别打分、归一化，取各自候选后合并排序；同一 chunk/文档在多个通道命中时，**谁分高算谁命中**。合并时实体/图谱命中的文档级结果享有同分优先权，并限制单次最多进入 5 条，避免宽泛实体词霸屏。

---

## 环境准备

在项目根目录创建 `.env`：

```bash
touch .env
```

### 最少配置

用于向量检索与 RAG：

```bash
OPENAI_API_KEY=your_api_key
OPENAI_BASE_URL=https://api.fe8.cn/v1
```

未配置时仍可运行 **BM25 + Wiki 图谱** 检索。

### 可选配置

```bash
# 嵌入模型
EMBEDDING_MODEL=text-embedding-3-large
EMBEDDING_DIMENSIONS=3072

# 对话模型（RAG 生成回复用）。不配置时默认沿用 OPENAI_API_KEY / OPENAI_BASE_URL
CHAT_MODEL=qwen3.6-plus
CHAT_BASE_URL=https://api.fe8.cn/v1
CHAT_API_KEY=your_chat_api_key

# 检索与缓存
WEIGHT_BM25=0.35
WEIGHT_GRAPH=0.35
WEIGHT_VECTOR=0.30
VECTOR_MIN_SCORE=0.35
EMBEDDING_CACHE_DIR=cache
```

`CHAT_API_KEY` / `CHAT_BASE_URL` 可单独指定，方便嵌入接口与对话接口使用不同厂商或不同 key。

安装依赖：

```bash
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn
```

---

## 启动后端

在项目根目录：

```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

首次启动且配置了有效 API Key 时，会自动对 Raw 文档进行切块并构建关键词索引与向量索引，后续直接从缓存文件加载。

---

## 启动前端

```bash
cd frontend
npm install
npm run dev
```

浏览器打开 http://localhost:5173 。开发模式下 `/api` 代理到 `http://127.0.0.1:8000` 。

---

## 命令行检索

```bash
python3 retrieval.py
```

---

## 检索说明

### 文档切块

每篇 Raw 文档的 `body_plain` 按 **500 字符切块、50 字符重叠**，用于关键词索引和向量索引。

- 关键词与向量检索返回 **chunk** 级结果。
- 实体/图谱检索返回 **整篇原始 Markdown 文档**，不做清洗或处理。

### 三通道策略

| 通道 | 检索单元 | 输出形式 |
|---|---|---|
| BM25 关键词 | chunk | 命中 chunk |
| Wiki 实体/图谱 | document | 命中整篇文档 |
| 向量语义 | chunk | 命中 chunk |

对每个查询：

1. 三种通道各自计算归一化分数；
2. BM25 / 向量通道取前 `top_k` 个 chunk，实体通道最多取 5 篇文档；
3. 合并候选，同一 chunk/文档出现多次时保留分数最高的通道及其命中原因；
4. 最终分数相同时，文档级（实体）结果优先于 chunk 级结果；
5. 按最终分数排序，返回整体前 `k` 个（默认 `top_k=10`）。

### 实体权重调参

`retrieval.py` 顶部提供两个常量：

```python
ENTITY_SCORE_BOOST = 1.5      # 实体通道分数 boost
ENTITY_MAX_RESULTS = 5        # 单次查询进入合并列表的实体文档上限
```

- 调大 `ENTITY_SCORE_BOOST` 会让实体命中结果更靠前；
- 调小 `ENTITY_MAX_RESULTS` 可减少宽泛实体词占满结果页的情况。

### 降级与容错

- 当向量 embedding 接口失败（余额不足、网络异常等）时，系统会自动降级为 **BM25 + Wiki 图谱** 检索，不影响搜索结果列表的展示。
- 当 RAG 对话接口失败时，前端答案区会显示错误提示，而不是空白。

---

## RAG 与模型回复

前端搜索后会通过 `/api/rag/stream` 流式获取模型回答，流程如下：

1. 先执行检索，把检索结果推送给前端；
2. 再用 `CHAT_MODEL` 调用大模型生成回答；
3. 如果模型接口无返回或调用失败，会推送一条 `error` 事件，前端显示“LLM 未返回内容，请检查模型 API 余额或 CHAT_MODEL/CHAT_BASE_URL/CHAT_API_KEY 配置”。

因此，**看到搜索结果但看不到模型回复，通常是对话 API 余额不足或配置有误**。

---

## 目录说明

| 路径 | 说明 |
|------|------|
| `Raw/` | 原始 Markdown 文档 |
| `Wiki/concept/`、`Wiki/entity/` | 概念与实体词条 |
| `retrieval.py` | 检索核心（切块、索引、三通道检索） |
| `embedding.py` | 向量嵌入与 `.npz` 持久化 |
| `backend/` | FastAPI 接口（搜索、RAG、SSE 流） |
| `frontend/` | React 首页 |
| `spec/` | 规格说明 |
| `cache/` | 索引缓存（`keyword_index.pkl`、`vector_index_*.npz`） |

---

## 缓存文件

首次构建后会生成：

- `cache/keyword_index.pkl` —— chunk 级 BM25 关键词索引
- `cache/vector_index_{model}.npz` —— chunk 级向量索引

文档内容变化、新增/删除 Raw 文件，或更换嵌入模型时，系统会自动重新构建对应索引。
