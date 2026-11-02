# ShenZhi RAG

混合检索知识库问答系统：向量检索 + 图谱多跳 + 跨会话长期记忆，面向简历与面试演示。

> 当前状态：M3 对话链路进行中，T3.1 会话、T3.2 短期窗口/Prompt、T3.3 查询改写已完成；下一步 SSE 问答与引用。

## 技术栈

| 层 | 选型 |
|:--|:--|
| 后端 | Python 3.13（本机） · FastAPI · SQLAlchemy |
| 存储 | PostgreSQL + pgvector（业务与向量）· Neo4j（图谱，官方 neo4j 驱动） |
| 模型 | bge-small-zh-v1.5（512 维）· OpenAI 兼容 LLM（openai SDK） |
| 前端 | Vue 3 · Vite · Naive UI · cytoscape |

## 目录结构

```text
.
├─ app/                 后端应用（api / services / rag / models / workers）
├─ web/                 前端（Vue 3 + Vite，T1.8 起）
├─ migrations/          SQL 迁移（T0.3 起）
├─ tests/               pytest
├─ eval/                评测集与脚本（T5.1 起）
├─ scripts/             造数与演示脚本
├─ docx/                PRD、指导书、教学、决策、验收、进度台账
├─ .env.example         环境变量模板（复制为 .env）
├─ pyproject.toml       依赖与工具配置
└─ README.md
```

## 快速开始（当前可用范围）

```bash
docker compose up -d          # 启动 PostgreSQL(pgvector) 与 Neo4j
docker compose ps             # 两个服务都应为 healthy（Neo4j 首启约 40 秒）
uv sync
uv run python -m scripts.migrate  # 建表（可重复执行）
cp .env.example .env          # PowerShell: Copy-Item .env.example .env
# 编辑 .env，至少填写 LLM_API_KEY
uv run uvicorn app.main:app --reload --port 8000
curl http://127.0.0.1:8000/health
# {"status":"ok"}

# 前端（另开终端；后端需保持运行）
cd web
pnpm install
pnpm dev                      # http://127.0.0.1:5173/knowledge
```

前端通过 Vite 将 `/api` 代理到 `http://127.0.0.1:8000`，浏览器首次访问会生成 UUID 存入 `localStorage` 并作为 `X-User-Id`。当前页面覆盖知识库新建/选择、上传、状态轮询、索引/重试与切片抽屉；图谱与对话页在后续阶段补齐。

## 环境变量

全部配置项见 `.env.example`，由 `app/config.py` 的 `Settings` 统一加载；
真实 `.env` 已被 `.gitignore` 排除，禁止提交密钥。

## 接口约定（T1.1 起）

- 除 `GET /health` 外，业务接口统一前缀 `/api`，并要求 `X-User-Id`（T1.2 起）。
- 每个响应带 `X-Request-ID`；客户端可传入 `[A-Za-z0-9._-]{1,128}` 的值用于串联日志，非法值会被替换。
- 错误响应统一为：

```json
{"code":"HTTP_404","message":"Not Found","request_id":"...","details":null}
```

- 日志为单行 ASCII JSON（stdout），访问日志包含
  `request_id/method/path/status_code/latency_ms`；不记录请求体、请求头与 query。

## 当前接口

| 方法 | 路径 | 说明 |
|:--|:--|:--|
| POST | `/api/kbs` | 创建知识库（`X-User-Id` 必填） |
| GET | `/api/kbs` | 知识库列表 |
| DELETE | `/api/kbs/{kb_id}` | 删除知识库（图清理 → 文档/切片级联；会话解绑；引用保留） |
| POST | `/api/kbs/{kb_id}/documents` | 上传文档（multipart：`file`、`index`；≤20 MB；pdf/docx/txt/md；`index=true` 自动排队向量索引） |
| GET | `/api/kbs/{kb_id}/documents` | 文档列表（含向量/图谱状态） |
| POST | `/api/documents/{doc_id}/index` | 触发索引（`{"types":["vector","graph"],"force":false}`；图谱待 T2.3） |
| POST | `/api/kbs/{kb_id}/search` | 向量检索（`{"query","top_k?","min_score?","strict?"}`；返回 hits/score/has_evidence/refusal） |
| GET | `/api/documents/{doc_id}/chunks?page=1&size=20` | 切片分页（`chunk_id/content/token_count/hit_count`；默认每页 20） |
| GET | `/api/documents/{doc_id}/graph` | 文档图谱（vertices/edges；最多 200 顶点/300 边，返回 truncated/totals） |
| DELETE | `/api/documents/{doc_id}` | 删除文档（图谱贡献清理 → 切片级联） |
| POST | `/api/conversations` | 新建会话（`{"kb_id"?,"title"?}`） |
| GET | `/api/conversations` | 当前用户会话列表（updated_at 倒序） |
| DELETE | `/api/conversations/{id}` | 删除会话（消息/引用级联，记忆保留） |
| GET | `/api/conversations/{id}/messages?before=&limit=20` | 历史消息（before 游标，升序 items + has_more/next_before） |

## 项目文档

| 文档 | 路径 |
|:--|:--|
| 需求基线 | `docx/PRD.md` |
| 开发流程 | `docx/AI开发指导说明书.md` |
| 进度台账 | `docx/PROGRESS.md` |
| 教学文档 | `docx/教学/` |

## 路线图

| 阶段 | 内容 | 状态 |
|:--|:--|:--|
| M0 | 骨架、compose、迁移 | 已完成 |
| M1 | 上传、切分、向量索引与检索 | 已完成（含前端最小页与切片查看） |
| M2 | 图谱抽取、多跳检索、可视化 | 已完成（含删除/重索引级联） |
| M3 | 多轮对话、改写、SSE、引用 | 进行中（T3.1–T3.3 完成） |
| M4 | 长期记忆抽取、召回、管理 | 未开始 |
| M5 | 评测、故障注入、交付文档 | 未开始 |
