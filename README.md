# ShenZhi RAG：复杂文档解析 + 知识图谱混合检索

面向企业复杂文档的 RAG 系统。文档先被解析成带来源定位的结构化块，再落成表/图资产；切片同时进入 pgvector 与 Neo4j；问答阶段向量、图谱、长期记忆三路并行，SSE 流式返回，并给出可回溯到切片、表格行号和图片的引用。

> 验证快照（2026-12-09）：官方模型 `deepseek-flash`（DeepSeek-V4.1-Flash，支持图片输入）；示例文档 713 KB DOCX；7 张图全部 VLM 图卡；600 行设备台账落成 CSV 资产；图谱 107 实体 / 168 关系；5 个多跳问题全部答对；`pytest` 297 passed，`pnpm typecheck` 通过。

## 1. 这份文档为什么能检验真实能力

示例文档：`docx/星河智造集团动力电池知识图谱测试汇编（2026）.docx`

| 维度 | 文档里的真实难点 |
|:--|:--|
| 结构 | 164 个段落、9 张表、7 张内嵌图；二级标题下混排列表、表格和图注 |
| 大表 | 表4「设备总台账」600 行 × 6 列，直接切片会淹没检索 |
| 图片 | 组织架构图、电芯代际关系、供货网络、产能柱状图、事件时间轴、成本结构 |
| 多跳链 | 汇报链：蒋维 → 周克明 → 罗敏 → 陈立行 |
| 供应链 | 星赣锂业 → 宜春基地 → LFP-M2 → 赣州基地 → QX-27100B → 赣州二厂 L4 |
| 客户链 | 江岭汽车 → QX-P08 → QX-27100B → L4 → 赣州二厂 → 赣州基地 |
| 事件链 | 宁波海岳设备故障 → SUP-2023-001 → 赣州基地减产 0.42 GWh |
| 噪声 | 600 行设备台账、修订记录、日期、状态值，不能进图谱污染实体 |

## 2. 端到端链路（按实际调用顺序）

1. **上传与解析**：`app/api/documents.py` 接收 `multipart`，`app/services/documents.py:42` 的 `create_document` 调用 `parse_document_with_assets`，把 DOCX 拆成 `HeadingBlock / ParagraphBlock / ListBlock / TableBlock / FigureBlock`。
2. **表/图资产**：`app/services/documents.py:68` 调用 `prepare_large_table_assets`；超过阈值的表只保留表头和首尾样例行，完整表写成 CSV 资产；图片原文件写入资产存储。
3. **切片与元数据**：`app/services/pipeline.py:102` 的 `run_document_pipeline` 先 `split_text`，再逐片构建 `section_path / table_no / row_start / row_end / figure_no / asset_id`；VLM 图卡在 `app/services/pipeline.py:205` 注入切片正文。
4. **双索引**：同一批切片写 pgvector；`app/services/pipeline.py:319` 的 `_run_graph` 逐片调用 `app/rag/graph_extract.py:109`，结果覆盖写入 Neo4j（保留旧切片清理）。
5. **问答**：`app/services/ask.py:184` 的 `collect_evidence` 并行跑向量、图谱、记忆三路；`app/services/ask.py:399` 的 `stream_ask_events` 生成 SSE 事件 `state → delta… → refs → done`；前端 `web/src/components/RefsPanel.vue:16` 按知识/图谱/记忆分组展示引用。

## 3. 复杂文档解析

### 3.1 DOCX 结构化解析

`app/parsers/docx.py:205` 的 `DocxParser` 按 `w:p` / `w:tbl` 顺序遍历正文，而不是只取纯文本：

- 标题层级：`_heading_level` 识别 `Heading 1/2`，维护 `heading_stack`，每个块都带 `section_path`。
- 表格：`app/parsers/docx.py:69` 的 `_extract_table` 处理合并单元格去重、表头行、键值表布局，并保留 `table_no` 与行列数。
- 图片：`app/parsers/docx.py:149` 的 `_figure_assets` 从 `a:blip` 读取关系 ID，落出图片二进制、SHA256、`figure_no` 和图注。
- 序列化：`app/parsers/serialize.py:44` 把每行表格写成 `表4#12｜设备编号=…；状态=…` 的行卡，而不是整张表拍平；`app/parsers/serialize.py:95` 再把块拼成检索文本。

### 3.2 600 行大表：摘要 + CSV 资产

阈值在 `app/config.py:40`（默认 500 行 / 20000 字符）。表4 超过阈值后：

- 正文只保留表名、列名、`总行数=600；列数=6`、首 5 行和末 5 行；
- 完整 600 行写成 `text/csv` 资产，通过 `GET /api/assets/{asset_id}/table` 下载；
- 切片里会明确出现「完整表已保存为表资产」，模型回答时能区分“摘要”与“完整表”。

![600 行设备台账：切片只保留摘要，完整表落成 CSV 资产](assets/screenshots/03-chunk-large-table.png)

### 3.3 图片：VLM 图卡 + 原图随切片展示

`app/services/enrichment.py:234` 的 `enrich_document_figures` 先按图注分类：组织架构、网络、时间轴、柱状图等结构图直接走 VLM（`app/services/enrichment.py:108`），输出 `summary / data_rows / relation_rows / uncertain`；`app/services/pipeline.py:205` 再把图卡行拼进对应图片切片。

本次 7 张图全部成功（7/7，128.4 秒）。图1 的组织架构图被转成 12 条汇报关系，例如：

```text
罗敏（星河智造集团总裁）--汇报-->陈立行（星河智造集团董事长）
周克明（首席技术官）--汇报-->罗敏（星河智造集团总裁）
蒋维（合肥研究院院长）--汇报-->周克明（首席技术官）
```

图1 切片原图直接显示在切片抽屉中；图片接口要求 `X-User-Id`，前端由 `web/src/components/AssetImage.vue` 带请求头取图并生成本地 object URL，避免 `<img>` 裸链接 401。

![图1 组织架构图随切片展示，VLM 图卡注入后该切片 1117 tokens](assets/screenshots/04-chunk-figure.png)

![VLM 图卡：组织架构图被转成 12 条汇报关系，不确定项保留为一条文字供复核](assets/screenshots/08-vlm-card.png)

### 3.4 切片元数据

`app/services/pipeline.py:42` 的 `ChunkMetaBuilder` 负责：

- `section_path`：块所在的标题路径；
- `table_no`：取切片里**出现次数最多**的表号，避免一个切片横跨表3表尾和表4摘要时被标成表3；
- `row_start / row_end`：大表摘要识别 `总行数=600` 后写成 `1-600`；
- `figure_no / asset_id`：无 VLM 时也能从图注 `图1　…` 识别图号并关联原图。

切片的 token 上限来自 BGE：`chunk_size=500`。`app/rag/splitter.py:52` 的 `BgeTokenCounter.split` 用 tokenizer 的字符偏移切原文，而不是 `decode` 回文本，原因是 BERT 系中文 tokenizer 的 `decode` 会在汉字之间补空格（会把「星河智造」变成「星 河 智 造」）。

![切片抽屉：18 个切片，每个切片带类型、表号/图号、标题路径和命中次数](assets/screenshots/02-chunks-top.png)

## 4. 图谱索引与多跳检索

### 4.1 抽取

`app/rag/graph_extract.py:109` 对每个切片调用一次 LLM：

- 实体类型限定 `PERSON / ORGANIZATION / LOCATION / PRODUCT / EVENT / OTHER`；
- 每块最多 20 实体、40 关系，关系两端必须在同一块实体集合内；
- Prompt 明确排除设备台账行、版本号、日期、状态值和表头，物料名（碳酸锂、LFP-M2、隔膜、电解液）按 `PRODUCT` 处理；
- `GRAPH_EXTRACT_MAX_TOKENS=16384`，配合 `LLM_REASONING_EFFORT=low`，避免思考模型把 4096 token 全部用在 `reasoning_content` 上导致 JSON 截断。

本次抽取结果：**107 个实体、168 条关系**。供应链 7 家供应商（星赣锂业、宁波海岳、江苏鸿宇、苏州精工、湖南瑞丰、张家港恒誉等）和 `LFP-M2 / 碳酸锂 / 隔膜 PE-9μm / 电解液 EL-320` 均已进图；日期、版本号、设备名称不再作为实体。

### 4.2 检索

`app/rag/graph_search.py:76` 的 `graph_search`：

1. 先用 LLM 从问题里抽实体（最多 10 个起点）；
2. 按名字在 Neo4j 找起点；
3. 逐跳扩展，每方向每跳最多 10 个邻居，最多 3 跳，15 秒超时；
4. 返回实体、关系和路径，每条都带 `chunk_ids`，供前端回溯到切片。

![文档图谱：107 个实体、168 条关系，按类型着色](assets/screenshots/07-doc-graph.png)

### 4.3 问答与引用

`app/services/ask.py:184` 三路并行：

- 向量：pgvector + BGE，命中切片；
- 图谱：起点实体 + 3 跳关系；
- 记忆：跨会话长期记忆（M4）。

`app/services/ask.py:399` 逐字流式输出；结束后把 `refs` 落库，前端 `RefsPanel` 把知识、图谱、记忆分组展示。图谱关系以 `星赣锂业 —供应→ 宜春基地` 的形式呈现，并附对应切片编号。

## 5. 实测问题与答案

演示库：`星河智造动力电池图谱（2026）`，`top_k=8`、`min_score=0.4`、`max_hops=3`。以下 5 题均来自文档第 7 章「图谱验证链」，回答与引用来自真实请求（非预置答案）。

| # | 问题 | 回答/链路 | 引用 |
|:--|:--|:--|:--|
| 1 | 蒋维的完整汇报链是什么？请一直说到董事长。 | 蒋维 → 周克明 → 罗敏 → 陈立行 | 58 条（向量 8 + 图谱 50） |
| 2 | 星赣锂业供应的碳酸锂最终用于哪款电芯？请给出从供应商到产线的完整链路。 | 星赣锂业 → 宜春基地（碳酸锂）→ LFP-M2 → 赣州基地 → QX-27100B → 赣州二厂 L4 | 58 条（向量 8 + 图谱 50） |
| 3 | 江岭汽车采购的 QX-P08 使用哪款电芯？该电芯由哪条产线生产、属于哪个基地？ | 江岭汽车 → QX-P08 → QX-27100B → 赣州二厂 L4 → 赣州基地 | 58 条（向量 8 + 图谱 50） |
| 4 | SUP-2023-001 断供事件是谁导致的？影响了哪个基地、减产多少？ | 宁波海岳设备故障 → SUP-2023-001 → 赣州基地减产 0.42 GWh | 58 条（向量 8 + 图谱 50） |
| 5 | 表4 设备总台账有多少行？完整的表格保存在哪里？ | 600 行 / 6 列；完整表已保存为表资产（CSV） | 8 条向量（表4 L1-L600 等） |

本轮回答耗时 5.4–14.7 秒/题。第 2 题的引用面板展开后可以直接看到 `R1 星赣锂业 —供应→ 宜春基地`、`R2 LFP-M2 —供应→ 赣州基地`、`R3 QX-P08 —使用；配套→ QX-27100B`、`R4 SUP-2023-001 —导致；影响→ 赣州基地` 等关系。

![供应链多跳：回答、知识引用与图谱关系三元组同时可见](assets/screenshots/05-chat-graph-refs.png)

![大表问答：引用显示表4 L1-L600、标题路径和切片号](assets/screenshots/06-chat-table.png)

## 6. 知识库与管线状态

![知识库总览：文档完成解析、向量索引和图谱索引；top_k 8 / min_score 0.4](assets/screenshots/01-knowledge.png)

一次完整处理的实测数据：

| 指标 | 数值 |
|:--|:--|
| 文档 | 713 KB，164 段，9 表，7 图 |
| 切片 | 18 个（表 12 / 图 2 / 文本 4） |
| 表资产 | 表4 600 行 CSV 1 个 |
| 图资产 | 7 张原图；VLM 图卡 7/7 成功 |
| 向量索引 | 约 12 秒 |
| 图谱索引 | 383 秒（18 次 LLM 抽取） |
| 图谱规模 | 107 实体 / 168 关系 |

## 7. 快速开始

依赖：Docker（PostgreSQL + pgvector、Neo4j）、Python 3.13、Node.js + pnpm。

```bash
docker compose up -d          # PostgreSQL(pgvector) + Neo4j
uv sync
uv run python -m scripts.migrate
cp .env.example .env          # 编辑 .env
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

启动后端与前端（Windows 可直接运行 `start.bat`，端口为 8001 / 5173）：

```bash
uv run uvicorn app.main:app --host 127.0.0.1 --port 8001
# 另开终端
cd web
pnpm install
VITE_API_PROXY=http://127.0.0.1:8001 pnpm dev --port 5173
```

打开 `http://127.0.0.1:5173/knowledge`，新建知识库并上传 `docx/星河智造集团动力电池知识图谱测试汇编（2026）.docx`，勾选「上传后立即索引」。索引完成后：

- 「切片」查看 18 个切片、600 行表摘要和图1原图；
- 「图谱」查看 107 实体 / 168 关系；
- 「对话」新建会话，绑定该知识库，逐题提问。

## 8. 主要接口

| 方法 | 路径 | 说明 |
|:--|:--|:--|
| POST | `/api/kbs` | 新建知识库（`X-User-Id` 必填） |
| POST | `/api/kbs/{kb_id}/documents` | 上传文档（`multipart`：`file`、`index`） |
| GET | `/api/documents/{doc_id}/progress` | 管线状态：解析/切片/向量/图谱 |
| POST | `/api/documents/{doc_id}/index` | 重建索引（`types`：`vector` / `graph`） |
| GET | `/api/documents/{doc_id}/chunks` | 切片分页（含 `section_path/table_no/figure_no`） |
| GET | `/api/documents/{doc_id}/graph` | 文档图谱（最多 200 顶点 / 300 边） |
| GET | `/api/documents/{doc_id}/assets` | 图片 / 表资产列表 |
| POST | `/api/documents/{doc_id}/enrich` | 生成 VLM 图卡 |
| GET | `/api/assets/{asset_id}/image` | 原图（需 `X-User-Id`） |
| GET | `/api/assets/{asset_id}/table` | 完整表 CSV |
| POST | `/api/kbs/{kb_id}/search` | 纯向量检索（调试用） |
| POST | `/api/conversations` | 新建会话（可绑定 `kb_id`） |
| POST | `/api/conversations/{id}/ask` | SSE 问答：`state/delta/refs/done` |
| GET | `/api/conversations/{id}/messages/{mid}/refs` | 某条回答的引用 |

## 9. 目录与文档

```text
app/                   后端（api / services / parsers / rag / workers）
web/                   前端（Vue 3 + Vite + Naive UI + cytoscape）
migrations/            SQL 迁移
docx/                  需求、进度、教学、验收与本次演示截图
eval/                  评测集（T5.1 50 题）
scripts/               迁移、造数、演示脚本
```

| 文档 | 路径 |
|:--|:--|
| 需求基线 | `docx/PRD.md` |
| 开发流程 | `docx/AI开发指导说明书.md` |
| 进度台账 | `docx/PROGRESS.md` |
| 演示截图 | `assets/screenshots/` |

## 10. 工程化修复与边界

本次用真实文档跑链路时修复的问题：

- **中文切片逐字空格**：`app/rag/splitter.py:52` 改为按 tokenizer 字符偏移切原文，`tail` 同理；否则 `decode` 会在汉字间补空格。
- **图号丢失导致原图不显示**：`app/services/pipeline.py:42` 的图块识别兼容图注 `图1　…`，不再只认 VLM 的 `图1｜…`。
- **切片跨表导致表号错位**：同一片里出现多张表时取出现次数最多的表号，表4 摘要不再被标成表3。
- **资产图片 401**：`web/src/components/AssetImage.vue` 带 `X-User-Id` 拉取 blob，再生成 object URL。
- **只支持流式的网关**：`app/rag/llm.py:97` 的非流式调用内部走 SSE 聚合，兼容只回 `text/event-stream` 的网关。
- **思考模型截断 JSON**：`app/rag/graph_extract.py:14` 将抽取上限提到 16384，并通过 `app/rag/llm.py:55` 注入 `reasoning_effort=low`；否则 18 块里 10 块只返回思考内容、正文为空。

仍需注意：

- BGE-small-zh 的 512 token 上限决定了 `chunk_size=500`；600 行表摘要会跨 2 个切片，表号已修正，但同一个切片的 `section_path` 仍可能取到片内最后一个标题。
- VLM 图卡不是无条件可信：图1 的卡把「李慕」读成「李莫」，系统保留了 `review_status / uncertain` 字段供人工复核。
- 图谱仍有少量短语节点（如「设备总台账」「减产 0.42 GWh」），属于抽取粒度问题；可通过更细的 Prompt 或人工审核继续收敛。
- T5.2 的 vector / graph / hybrid 三配置评测尚未开始；当前 5 题是链路验收，不是正式评测集指标。
