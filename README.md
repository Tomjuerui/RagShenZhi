# ShenZhi RAG

**把复杂企业文档变成可追问、可追溯的知识图谱。**

ShenZhi RAG 是一个面向企业复杂文档的检索增强生成（RAG）系统。它不只做“切片 + 向量检索”：DOCX 的标题层级、表格行、600 行大表、组织架构图都会被解析成带来源定位的结构化数据；切片同时写入 pgvector 和 Neo4j；回答时向量检索、图谱多跳、长期记忆三路并行，并给出可回溯到切片、表格行号和图片的引用。

适合产品手册、工艺文件、供应链资料、制度文件这类“文档多、表格多、实体关系复杂”的内部知识库场景。

<img src="assets/screenshots/07-doc-graph.png" alt="文档图谱：107 个实体、168 条关系" width="100%">

## 它解决什么问题

普通 RAG 通常把文档按段切片后直接做向量检索，遇到复杂文档会暴露三个问题：

- **表格被打散**：600 行台账切碎后，模型既答不出总行数，也找不到某一行。
- **图片丢失**：组织架构图、供货网络图里的关系无法进入检索。
- **跨段关系答不出**：汇报链、供应链、客户—产品—产线这类问题需要多跳推理，单段向量检索很难覆盖。

ShenZhi RAG 的做法是：先把文档解析成带结构信息的块，再把表格和图片落成可追溯的资产，最后把切片同时写入向量库和图谱，让“查事实”和“查关系”各走各的通道，最后合并成带引用的回答。

## 核心能力

- **复杂文档解析**：DOCX / PDF / XLSX；保留标题层级、列表、表格、图注和图片；表格按行转成行卡，合并单元格做去重。
- **大表与图片资产**：超过阈值的表只保留表头、总行数和首尾样例行，完整表写成 CSV；图片原图入库，结构图交给 VLM 生成 `summary / data_rows / relation_rows` 图卡。
- **图谱索引与多跳问答**：按切片抽取实体关系写入 Neo4j，支持最多 3 跳扩展；每条关系都带 `chunk_ids`，可以回到原文。
- **混合检索**：向量、图谱、长期记忆三路并行；SSE 流式输出；引用面板按“知识 / 图谱 / 记忆”分组。
- **可运维**：索引版本化、失败隔离、幂等重试、用户隔离；前端展示解析/切片/向量/图谱各阶段状态。

## 效果预览

以下截图来自示例文档 `docx/星河智造集团动力电池知识图谱测试汇编（2026）.docx`（713 KB，164 个段落、9 张表、7 张内嵌图）。这份文档解析出 **107 个实体、168 条关系**。

### 600 行大表

表4「设备总台账」600 行 × 6 列。正文只保留摘要和首尾样例，完整表落成 CSV 资产；切片里能直接看到“总行数=600、完整表已保存为表资产”。

![600 行设备台账：切片保留摘要，完整表落成 CSV 资产](assets/screenshots/03-chunk-large-table.png)

### 切片视图

每个切片都带类型、表号或图号、标题路径和命中次数，点开就能看到原文和资产。

![切片抽屉：18 个切片，带表号/图号、标题路径和命中次数](assets/screenshots/02-chunks-top.png)

### 图片转图卡

组织架构图原图随切片展示，VLM 把图里的汇报关系转成 12 条结构化关系行，并保留“不确定项”供人工复核。

![图1 原图随切片展示](assets/screenshots/04-chunk-figure.png)

![VLM 图卡：组织架构图转成 12 条汇报关系](assets/screenshots/08-vlm-card.png)

## 示例问答

示例知识库绑定上述汇编文档，`top_k=8`、`min_score=0.4`、`max_hops=3`。以下回答与引用均来自真实请求。

| 问题 | 回答 |
|:--|:--|
| 蒋维的完整汇报链是什么？请一直说到董事长。 | 蒋维 → 周克明 → 罗敏 → 陈立行 |
| 星赣锂业供应的碳酸锂最终用于哪款电芯？请给出从供应商到产线的完整链路。 | 星赣锂业 → 宜春基地（碳酸锂）→ LFP-M2 → 赣州基地 → QX-27100B → 赣州二厂 L4 |
| 江岭汽车采购的 QX-P08 使用哪款电芯？该电芯由哪条产线生产、属于哪个基地？ | 江岭汽车 → QX-P08 → QX-27100B → 赣州二厂 L4 → 赣州基地 |
| SUP-2023-001 断供事件是谁导致的？影响了哪个基地、减产多少？ | 宁波海岳设备故障 → SUP-2023-001 → 赣州基地减产 0.42 GWh |
| 表4 设备总台账有多少行？完整的表格保存在哪里？ | 600 行 / 6 列；完整表已保存为表资产（CSV） |

供应链问题返回 58 条引用（向量 8 + 图谱 50），展开图谱组可以直接看到 `星赣锂业 —供应→ 宜春基地`、`LFP-M2 —供应→ 赣州基地`、`QX-P08 —使用；配套→ QX-27100B` 等关系；大表问题的引用会显示 `表4 L1-L600`、标题路径和切片号。

![供应链多跳：回答、知识引用与图谱关系同时展示](assets/screenshots/05-chat-graph-refs.png)

![大表问答：引用显示表4 L1-L600、标题路径和切片号](assets/screenshots/06-chat-table.png)

## 系统架构

```mermaid
flowchart LR
    U[上传 DOCX / PDF / XLSX] --> P[文档解析<br/>标题 / 列表 / 表格 / 图片]
    P --> A[资产<br/>大表 CSV · 图片原图]
    P --> C[切片<br/>section_path / table_no / figure_no]
    A --> V[VLM 图卡]
    V --> C
    C --> E[(pgvector)]
    C --> G[LLM 实体关系抽取] --> N[(Neo4j)]
    Q[用户问题] --> R[查询改写]
    R --> E
    R --> N
    R --> M[(长期记忆)]
    E --> S[Prompt + SSE 生成]
    N --> S
    M --> S
    S --> O[回答 + 引用]
```

关键模块：

| 模块 | 路径 | 职责 |
|:--|:--|:--|
| 文档解析 | `app/parsers/docx.py:205` | 按 `w:p` / `w:tbl` 顺序解析标题、列表、表格、图片 |
| 序列化 | `app/parsers/serialize.py:44` | 表格行卡、大表摘要、图片块转检索文本 |
| 资产 | `app/services/table_assets.py:36` | 大表写 CSV，保存摘要和行数 |
| 管线 | `app/services/pipeline.py:102` | 切片、元数据、VLM 图卡注入、向量与图谱索引 |
| 图卡 | `app/services/enrichment.py:234` | 图片分类、VLM 图卡、OCR 冲突检查 |
| 图谱 | `app/rag/graph_extract.py:109`、`app/rag/graph_search.py:76` | 实体关系抽取、Neo4j 多跳检索 |
| 问答 | `app/services/ask.py:399` | 三路并行检索、SSE 流式回答、引用落库 |
| 前端 | `web/src/views/`、`web/src/components/` | 知识库、切片抽屉、图谱抽屉、对话与引用面板 |

## 快速开始

依赖：Docker（PostgreSQL + pgvector、Neo4j）、Python 3.13、Node.js + pnpm。

```bash
docker compose up -d
uv sync
uv run python -m scripts.migrate
cp .env.example .env
```

当前演示使用官方 DeepSeek，`.env` 至少包含：

```dotenv
LLM_BASE_URL=https://api.deepseek.com
LLM_API_KEY=sk-你的密钥
LLM_MODEL=deepseek-flash
LLM_REASONING_EFFORT=low
LLM_TIMEOUT=90

# 同一模型支持图片输入，可直接作为 VLM
VLM_BASE_URL=https://api.deepseek.com
VLM_API_KEY=sk-你的密钥
VLM_MODEL=deepseek-flash
VLM_TIMEOUT=120
```

启动后端与前端（Windows 可直接运行 `start.bat`）：

```bash
uv run uvicorn app.main:app --host 127.0.0.1 --port 8001

# 另开终端
cd web
pnpm install
VITE_API_PROXY=http://127.0.0.1:8001 pnpm dev --port 5173
```

打开 `http://127.0.0.1:5173/knowledge`：

1. 新建知识库；
2. 上传 `docx/星河智造集团动力电池知识图谱测试汇编（2026）.docx`，勾选「上传后立即索引」；
3. 等待「处理状态 / 向量状态 / 图谱状态」全部完成；
4. 在「切片」里查看表格摘要、图片和 VLM 图卡，在「图谱」里查看实体关系；
5. 打开「对话」，新建会话并绑定该知识库，逐题提问。

![知识库总览：解析、向量索引、图谱索引状态](assets/screenshots/01-knowledge.png)

## 技术栈

| 层 | 选型 |
|:--|:--|
| 后端 | Python 3.13 · FastAPI · SQLAlchemy |
| 存储 | PostgreSQL + pgvector（业务与向量） · Neo4j（图谱） |
| 模型 | BGE-small-zh-v1.5（512 维） · DeepSeek-V4.1-Flash（文本 + 图片） |
| 前端 | Vue 3 · Vite · Naive UI · cytoscape |
| 质量 | pytest（297 passed） · ruff · vue-tsc |

## 项目结构

```text
.
├─ app/                 后端（api / services / parsers / rag / workers）
├─ web/                 前端（Vue 3 + Vite）
├─ migrations/          SQL 迁移
├─ assets/screenshots/  README 截图
├─ docx/                PRD、进度、教学、验收（本地保留，不入库）
├─ eval/                评测集（T5.1 50 题）
├─ scripts/             迁移、造数、演示脚本
├─ docker-compose.yml
└─ start.bat            Windows 一键启动
```

## 主要接口

| 方法 | 路径 | 说明 |
|:--|:--|:--|
| POST | `/api/kbs` | 新建知识库（`X-User-Id` 必填） |
| POST | `/api/kbs/{kb_id}/documents` | 上传文档（`multipart`：`file`、`index`） |
| GET | `/api/documents/{doc_id}/progress` | 管线状态：解析/切片/向量/图谱 |
| POST | `/api/documents/{doc_id}/index` | 重建索引（`types`：`vector` / `graph`） |
| GET | `/api/documents/{doc_id}/chunks` | 切片分页（含表号、图号、标题路径） |
| GET | `/api/documents/{doc_id}/graph` | 文档图谱 |
| GET | `/api/documents/{doc_id}/assets` | 图片 / 表资产列表 |
| POST | `/api/documents/{doc_id}/enrich` | 生成 VLM 图卡 |
| GET | `/api/assets/{asset_id}/image` | 原图（需 `X-User-Id`） |
| GET | `/api/assets/{asset_id}/table` | 完整表 CSV |
| POST | `/api/conversations` | 新建会话（可绑定 `kb_id`） |
| POST | `/api/conversations/{id}/ask` | SSE 问答：`state/delta/refs/done` |

## 文档与状态

| 文档 | 路径 |
|:--|:--|
| 需求基线 | `docx/PRD.md` |
| 开发流程 | `docx/AI开发指导说明书.md` |
| 进度台账 | `docx/PROGRESS.md` |
| 教学文档 | `docx/教学/` |

当前进度：M0 骨架、M1 向量检索、M2 图谱、M3 对话、M4 长期记忆已完成；M5 评测中 T5.1 已完成，T5.2（vector / graph / hybrid 三配置评测）待开始。

## 工程说明

- BGE-small-zh 的上下文上限是 512 token，因此默认 `chunk_size=500`；600 行表摘要会跨 2 个切片，表号已按“出现次数最多的表”修正。
- VLM 图卡不是无条件可信：示例中组织架构图把「李慕」读成「李莫」，资产保留 `review_status / uncertain` 供人工复核。
- 图谱仍有少量短语节点（如「设备总台账」「减产 0.42 GWh」）；可通过更细的抽取 Prompt 或人工审核继续收敛。
- 当前示例使用官方思考模型，抽取侧设置 `reasoning_effort=low` 和 `max_tokens=16384`，避免 `reasoning_content` 占满输出预算导致 JSON 截断。
