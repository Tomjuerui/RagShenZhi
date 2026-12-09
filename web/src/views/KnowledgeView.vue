<script setup lang="ts">
import {
  NAlert,
  NButton,
  NCheckbox,
  NDataTable,
  NEmpty,
  NInput,
  NPopconfirm,
  NSpace,
  NTag,
  NTooltip,
  NUpload,
  useMessage,
} from "naive-ui";
import type { DataTableColumns, UploadCustomRequestOptions } from "naive-ui";
import { computed, h, onBeforeUnmount, onMounted, ref, watch } from "vue";

import { ApiError } from "../api/client";
import {
  createKb,
  deleteDocument,
  deleteKb,
  listDocuments,
  listKbs,
  triggerIndex,
  uploadDocument,
} from "../api/knowledge";
import ChunkDrawer from "../components/ChunkDrawer.vue";
import GraphDrawer from "../components/GraphDrawer.vue";
import type { DocumentItem, KB } from "../types";

type TagType = "default" | "error" | "info" | "success" | "warning";

const ACTIVE_STATUSES = new Set<string>(["pending", "running"]);
const STATUS_TEXT: Record<string, string> = {
  pending: "等待",
  running: "进行中",
  done: "完成",
  failed: "失败",
};
const STATUS_TYPE: Record<string, TagType> = {
  pending: "default",
  running: "info",
  done: "success",
  failed: "error",
};
const PIPELINE_TEXT: Record<string, string> = {
  UPLOADED: "待索引",
  PARSING: "解析中",
  ENRICHING: "图片增强",
  CHUNKING: "切片中",
  EMBEDDING: "向量化",
  INDEXING: "索引中",
  COMPLETED: "完成",
  COMPLETED_WITH_WARNINGS: "完成（有警告）",
  FAILED: "失败",
  CANCELLED: "已取消",
};
const PIPELINE_TYPE: Record<string, TagType> = {
  UPLOADED: "default",
  PARSING: "info",
  ENRICHING: "info",
  CHUNKING: "info",
  EMBEDDING: "info",
  INDEXING: "info",
  COMPLETED: "success",
  COMPLETED_WITH_WARNINGS: "warning",
  FAILED: "error",
  CANCELLED: "default",
};

const message = useMessage();
const kbs = ref<KB[]>([]);
const selectedKbId = ref<number | null>(null);
const newKbName = ref("");
const creatingKb = ref(false);
const documents = ref<DocumentItem[]>([]);
const loadingDocs = ref(false);
const errorText = ref("");
const indexOnUpload = ref(true);
const drawerVisible = ref(false);
const activeDoc = ref<DocumentItem | null>(null);
const graphVisible = ref(false);
const activeGraphDoc = ref<DocumentItem | null>(null);
let pollTimer: number | undefined;
let hadActiveDocs = false;

const selectedKb = computed(
  () => kbs.value.find((kb) => kb.id === selectedKbId.value) ?? null,
);

function selectKb(id: number): void {
  if (id !== selectedKbId.value) {
    selectedKbId.value = id;
  }
}

async function refreshKbsQuiet(): Promise<void> {
  try {
    kbs.value = await listKbs();
  } catch {
    return; // 主操作已有 toast；侧栏计数保持旧值，下一次刷新会自愈
  }
}

const docSummary = computed(() => {
  let done = 0;
  let active = 0;
  let failed = 0;
  for (const doc of documents.value) {
    if (doc.embed_status === "failed" || doc.graph_status === "failed") {
      failed += 1;
    } else if (
      ACTIVE_STATUSES.has(doc.embed_status) ||
      ACTIVE_STATUSES.has(doc.graph_status)
    ) {
      active += 1;
    } else if (doc.embed_status === "done" && doc.graph_status === "done") {
      done += 1;
    }
  }
  return { total: documents.value.length, done, active, failed };
});

function fileType(title: string): string {
  const ext = title.split(".").pop();
  return ext && ext !== title && ext.length <= 4 ? ext.toUpperCase() : "DOC";
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function statusText(status: string): string {
  return STATUS_TEXT[status] ?? status;
}

function statusType(status: string): TagType {
  return STATUS_TYPE[status] ?? "default";
}

function pipelineText(status?: string): string {
  return status ? (PIPELINE_TEXT[status] ?? status) : "-";
}

function pipelineType(status?: string): TagType {
  return status ? (PIPELINE_TYPE[status] ?? "default") : "default";
}

function stopPolling(): void {
  if (pollTimer !== undefined) {
    window.clearInterval(pollTimer);
    pollTimer = undefined;
  }
}

function ensurePolling(): void {
  const active = documents.value.some(
    (doc) =>
      ACTIVE_STATUSES.has(doc.embed_status) ||
      ACTIVE_STATUSES.has(doc.graph_status),
  );
  if (!active) {
    stopPolling();
    if (hadActiveDocs) {
      hadActiveDocs = false;
      void refreshKbsQuiet();
    }
    return;
  }
  hadActiveDocs = true;
  if (pollTimer === undefined) {
    pollTimer = window.setInterval(() => {
      void refreshDocuments();
    }, 3000);
  }
}

async function refreshDocuments(): Promise<void> {
  if (selectedKbId.value === null || loadingDocs.value) {
    return;
  }
  loadingDocs.value = true;
  try {
    documents.value = await listDocuments(selectedKbId.value);
    errorText.value = "";
  } catch (error) {
    errorText.value = errorMessage(error);
  } finally {
    loadingDocs.value = false;
    ensurePolling();
  }
}

async function refreshKbs(preferredId?: number): Promise<void> {
  kbs.value = await listKbs();
  const current = preferredId ?? selectedKbId.value;
  const next =
    current !== null && kbs.value.some((kb) => kb.id === current)
      ? current
      : (kbs.value[0]?.id ?? null);
  if (next !== selectedKbId.value) {
    selectedKbId.value = next;
  }
}

async function handleCreateKb(): Promise<void> {
  const name = newKbName.value.trim();
  if (!name) {
    message.warning("请输入知识库名称");
    return;
  }
  creatingKb.value = true;
  try {
    const kb = await createKb(name);
    newKbName.value = "";
    await refreshKbs(kb.id);
    message.success("知识库已创建");
  } catch (error) {
    message.error(errorMessage(error));
  } finally {
    creatingKb.value = false;
  }
}

async function handleUpload(options: UploadCustomRequestOptions): Promise<void> {
  const file = options.file.file;
  if (selectedKbId.value === null) {
    message.warning("请先选择知识库");
    options.onError();
    return;
  }
  if (!file) {
    message.warning("未读取到文件");
    options.onError();
    return;
  }
  try {
    await uploadDocument(selectedKbId.value, file, indexOnUpload.value);
    options.onFinish();
    message.success("上传成功，正在索引");
    await Promise.all([refreshDocuments(), refreshKbsQuiet()]);
  } catch (error) {
    options.onError();
    message.error(errorMessage(error));
  }
}

function indexLabel(doc: DocumentItem): string {
  if (doc.embed_status === "running") {
    return "进行中";
  }
  if (doc.embed_status === "done") {
    return "重新索引";
  }
  if (doc.embed_status === "failed" && doc.retry_count >= 3) {
    return "强制重试";
  }
  return "索引";
}

async function handleIndex(doc: DocumentItem): Promise<void> {
  const force =
    doc.embed_status === "done" ||
    (doc.embed_status === "failed" && doc.retry_count >= 3);
  try {
    await triggerIndex(doc.id, force);
    message.success(force ? "已提交重新索引" : "已提交索引");
    await Promise.all([refreshDocuments(), refreshKbsQuiet()]);
  } catch (error) {
    if (
      error instanceof ApiError &&
      (error.code === "IDX_ALREADY_RUNNING" ||
        error.code === "IDX_RETRY_LIMIT_EXCEEDED")
    ) {
      message.warning(error.message);
    } else {
      message.error(errorMessage(error));
    }
  }
}

function openChunks(doc: DocumentItem): void {
  activeDoc.value = doc;
  drawerVisible.value = true;
}

function openGraph(doc: DocumentItem): void {
  activeGraphDoc.value = doc;
  graphVisible.value = true;
}

async function handleDeleteDocument(doc: DocumentItem): Promise<void> {
  try {
    await deleteDocument(doc.id);
    if (activeDoc.value?.id === doc.id) {
      drawerVisible.value = false;
      activeDoc.value = null;
    }
    if (activeGraphDoc.value?.id === doc.id) {
      graphVisible.value = false;
      activeGraphDoc.value = null;
    }
    message.success("文档已删除");
    await Promise.all([refreshDocuments(), refreshKbsQuiet()]);
  } catch (error) {
    message.error(errorMessage(error));
  }
}

async function handleDeleteKb(): Promise<void> {
  if (selectedKbId.value === null) {
    return;
  }
  try {
    await deleteKb(selectedKbId.value);
    message.success("知识库已删除");
    selectedKbId.value = null;
    graphVisible.value = false;
    activeGraphDoc.value = null;
    await refreshKbs();
  } catch (error) {
    message.error(errorMessage(error));
  }
}

function rowKey(row: DocumentItem): number {
  return row.id;
}

const columns: DataTableColumns<DocumentItem> = [
  {
    title: "文档名",
    key: "title",
    render: (row) =>
      h("div", { class: "doc-title" }, [
        h("div", { class: "doc-name" }, [
          h("span", { class: "doc-type" }, fileType(row.title)),
          h("span", { class: "doc-name-text" }, row.title),
        ]),
        row.error
          ? h(
              NTooltip,
              {},
              {
                trigger: () =>
                  h("span", { class: "doc-error" }, row.error ?? ""),
                default: () => row.error ?? "",
              },
            )
          : null,
      ]),
  },
  {
    title: "处理状态",
    key: "pipeline_status",
    render: (row) =>
      h(
        NTag,
        { type: pipelineType(row.pipeline_status) },
        { default: () => pipelineText(row.pipeline_status) },
      ),
  },
  {
    title: "向量状态",
    key: "embed_status",
    render: (row) =>
      h(
        NTag,
        { type: statusType(row.embed_status) },
        { default: () => statusText(row.embed_status) },
      ),
  },
  {
    title: "图谱状态",
    key: "graph_status",
    render: (row) =>
      h(
        NTag,
        { type: statusType(row.graph_status) },
        { default: () => statusText(row.graph_status) },
      ),
  },
  {
    title: "更新时间",
    key: "updated_at",
    render: (row) => new Date(row.updated_at).toLocaleString("zh-CN"),
  },
  {
    title: "操作",
    key: "actions",
    render: (row) =>
      h(
        NSpace,
        { size: 8 },
        {
          default: () => [
            h(
              NButton,
              { size: "small", onClick: () => openChunks(row) },
              { default: () => "切片" },
            ),
            h(
              NButton,
              { size: "small", onClick: () => openGraph(row) },
              { default: () => "图谱" },
            ),
            h(
              NButton,
              {
                size: "small",
                type: "primary",
                disabled: row.embed_status === "running",
                onClick: () => handleIndex(row),
              },
              { default: () => indexLabel(row) },
            ),
            h(
              NPopconfirm,
              {
                onPositiveClick: () => handleDeleteDocument(row),
              },
              {
                trigger: () =>
                  h(
                    NButton,
                    { size: "small", type: "error", quaternary: true },
                    { default: () => "删除" },
                  ),
                default: () => "删除后切片与图谱不可恢复，确认删除？",
              },
            ),
          ],
        },
      ),
  },
];

watch(selectedKbId, (value) => {
  stopPolling();
  documents.value = [];
  drawerVisible.value = false;
  activeDoc.value = null;
  graphVisible.value = false;
  activeGraphDoc.value = null;
  if (value !== null) {
    void refreshDocuments();
  }
});

onMounted(async () => {
  try {
    await refreshKbs();
  } catch (error) {
    errorText.value = errorMessage(error);
  }
});

onBeforeUnmount(stopPolling);
</script>

<template>
  <div class="page">
    <header class="page-header">
      <div>
        <h1>ShenZhi RAG</h1>
        <p class="subtitle">知识库 · 多库管理与文档</p>
      </div>
      <router-link to="/chat" class="nav-link">对话 →</router-link>
    </header>

    <n-alert v-if="errorText" type="error" class="alert">
      {{ errorText }}
    </n-alert>

    <div class="kb-layout">
      <aside class="kb-sidebar">
        <div class="kb-create">
          <n-input
            v-model:value="newKbName"
            placeholder="新知识库名称"
            size="small"
            @keyup.enter="handleCreateKb"
          />
          <n-button
            size="small"
            type="primary"
            secondary
            :loading="creatingKb"
            @click="handleCreateKb"
          >
            新建
          </n-button>
        </div>
        <div class="kb-list">
          <button
            v-for="kb in kbs"
            :key="kb.id"
            type="button"
            class="kb-item"
            :class="{ active: kb.id === selectedKbId }"
            @click="selectKb(kb.id)"
          >
            <span class="kb-item-name" :title="kb.name">{{ kb.name }}</span>
            <span class="kb-item-meta">
              <span class="kb-item-id">#{{ kb.id }}</span>
              <span class="kb-count">{{ kb.document_count ?? 0 }} 篇</span>
              <span v-if="kb.active_count" class="kb-badge active">
                进行中 {{ kb.active_count }}
              </span>
              <span v-if="kb.failed_count" class="kb-badge failed">
                失败 {{ kb.failed_count }}
              </span>
            </span>
          </button>
          <p v-if="kbs.length === 0" class="kb-list-empty">
            还没有知识库，先新建一个
          </p>
        </div>
      </aside>

      <main class="kb-main">
        <template v-if="selectedKb">
          <div class="kb-main-head">
            <div>
              <h2 class="kb-title">
                {{ selectedKb.name }}
                <span class="kb-title-id">#{{ selectedKb.id }}</span>
              </h2>
              <div class="kb-meta">
                <n-tag
                  size="small"
                  :type="selectedKb.strict ? 'success' : 'default'"
                  :bordered="false"
                >
                  {{ selectedKb.strict ? "严格模式" : "宽松模式" }}
                </n-tag>
                <n-tag size="small" type="info" :bordered="false">
                  top_k {{ selectedKb.top_k }}
                </n-tag>
                <n-tag size="small" type="info" :bordered="false">
                  min_score {{ selectedKb.min_score }}
                </n-tag>
                <n-tag size="small" type="info" :bordered="false">
                  max_hops {{ selectedKb.max_hops }}
                </n-tag>
              </div>
            </div>
            <n-popconfirm @positive-click="handleDeleteKb">
              <template #trigger>
                <n-button type="error" quaternary>删除知识库</n-button>
              </template>
              删除后该库文档、切片与图谱不可恢复，确认删除？
            </n-popconfirm>
          </div>

          <n-space align="center" size="small" class="toolbar">
            <n-checkbox v-model:checked="indexOnUpload">上传后立即索引</n-checkbox>
            <n-upload
              :custom-request="handleUpload"
              :show-file-list="false"
              accept=".pdf,.docx,.xlsx,.txt,.md"
            >
              <n-button type="primary">
                上传到「<span class="upload-target">{{ selectedKb.name }}</span>」
              </n-button>
            </n-upload>
            <n-button :loading="loadingDocs" @click="refreshDocuments">
              刷新
            </n-button>
          </n-space>

          <div v-if="documents.length > 0" class="doc-summary">
            <n-tag size="small" :bordered="false">文档 {{ docSummary.total }}</n-tag>
            <n-tag size="small" type="success" :bordered="false">
              完成 {{ docSummary.done }}
            </n-tag>
            <n-tag v-if="docSummary.active" size="small" type="info" :bordered="false">
              进行中 {{ docSummary.active }}
            </n-tag>
            <n-tag v-if="docSummary.failed" size="small" type="error" :bordered="false">
              失败 {{ docSummary.failed }}
            </n-tag>
          </div>

          <n-empty
            v-if="documents.length === 0"
            description="这个库还没有文档，上传一个试试"
            class="empty"
          />
          <n-data-table
            v-else
            :columns="columns"
            :data="documents"
            :loading="loadingDocs"
            :row-key="rowKey"
          />
        </template>
        <n-empty
          v-else
          description="从左侧选择知识库，或先新建一个"
          class="empty"
        />
      </main>
    </div>

    <ChunkDrawer v-model:show="drawerVisible" :doc="activeDoc" />
    <GraphDrawer v-model:show="graphVisible" :doc="activeGraphDoc" />
  </div>
</template>
