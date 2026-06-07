# 星辰数智 · 知识库问答

基于 Raw 项目文档与 Wiki 实体/概念图谱的混合检索（BM25 + 图谱 + 向量），React 前端 + FastAPI 后端。

## 环境准备

```bash
cp .env.example .env
# 编辑 .env，填写 OPENAI_API_KEY、OPENAI_BASE_URL（用于 text-embedding-3-large）
```

```bash
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn
```

未配置 API Key 时仍可运行 **BM25 + Wiki 图谱** 检索；向量通道需有效嵌入接口。

## 启动后端

在项目根目录：

```bash
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

## 启动前端

```bash
cd frontend
npm install
npm run dev
```

浏览器打开 http://localhost:5173 。开发模式下 `/api` 代理到 `http://127.0.0.1:8000` 。

## 命令行检索

```bash
python3 retrieval.py
```

## 目录说明

| 路径 | 说明 |
|------|------|
| `Raw/` | 原始 Markdown 文档 |
| `Wiki/concept/`、`Wiki/entity/` | 概念与实体词条 |
| `retrieval.py` | 检索核心 |
| `backend/` | FastAPI 接口 |
| `frontend/` | React 首页 |
| `spec/` | 规格说明 |
# llm_wiki
