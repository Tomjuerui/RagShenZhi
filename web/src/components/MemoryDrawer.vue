<script setup lang="ts">
import {
  NAlert,
  NButton,
  NDataTable,
  NDrawer,
  NDrawerContent,
  NEmpty,
  NInput,
  NModal,
  NPagination,
  NPopconfirm,
  NSelect,
  NSpace,
  NTag,
  useMessage,
} from "naive-ui";
import type { DataTableColumns } from "naive-ui";
import { computed, h, ref, watch } from "vue";

import {
  clearMemories,
  deleteMemory,
  listMemories,
  type MemoryStatusFilter,
  type MemoryTypeFilter,
} from "../api/memory";
import type { MemoryItem, MemoryPage } from "../types";

const PAGE_SIZE = 10;

const props = defineProps<{ show: boolean }>();
const emit = defineEmits<{ "update:show": [value: boolean] }>();

const message = useMessage();
const typeFilter = ref<MemoryTypeFilter>("all");
const statusFilter = ref<MemoryStatusFilter>("active");
const pageNo = ref(1);
const data = ref<MemoryPage>({
  items: [],
  total: 0,
  page: 1,
  size: PAGE_SIZE,
});
const loading = ref(false);
const errorText = ref("");
const clearModal = ref(false);
const clearInput = ref("");
const clearing = ref(false);

const typeOptions = [
  { label: "全部类型", value: "all" },
  { label: "事实", value: "fact" },
  { label: "事件（预留）", value: "event" },
];
const statusOptions = [
  { label: "有效", value: "active" },
  { label: "已删除", value: "deleted" },
  { label: "全部", value: "all" },
];

const canClear = computed(() => clearInput.value.trim() === "清空");
const pageCount = computed(() =>
  Math.max(1, Math.ceil(data.value.total / PAGE_SIZE)),
);

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

async function load(): Promise<void> {
  loading.value = true;
  try {
    data.value = await listMemories({
      type: typeFilter.value,
      status: statusFilter.value,
      page: pageNo.value,
      size: PAGE_SIZE,
    });
    errorText.value = "";
  } catch (error) {
    errorText.value = errorMessage(error);
  } finally {
    loading.value = false;
  }
}

async function handleDelete(row: MemoryItem): Promise<void> {
  try {
    await deleteMemory(row.id);
    message.success("记忆已删除");
    if (data.value.items.length === 1 && pageNo.value > 1) {
      pageNo.value -= 1;
    } else {
      await load();
    }
  } catch (error) {
    message.error(errorMessage(error));
  }
}

async function handleClear(): Promise<void> {
  clearing.value = true;
  try {
    const result = await clearMemories();
    message.success(
      result.deleted > 0
        ? `已清空 ${result.deleted} 条记忆`
        : "没有可清空的记忆",
    );
    clearModal.value = false;
    pageNo.value = 1;
    await load();
  } catch (error) {
    message.error(errorMessage(error));
  } finally {
    clearing.value = false;
  }
}

watch(
  () => props.show,
  (show) => {
    if (!show) {
      return;
    }
    if (pageNo.value !== 1) {
      pageNo.value = 1;
    } else {
      void load();
    }
  },
);

watch([typeFilter, statusFilter], () => {
  if (pageNo.value !== 1) {
    pageNo.value = 1;
  } else if (props.show) {
    void load();
  }
});

watch(pageNo, () => {
  if (props.show) {
    void load();
  }
});

watch(clearModal, (open) => {
  if (!open) {
    clearInput.value = "";
  }
});

const columns: DataTableColumns<MemoryItem> = [
  {
    title: "内容",
    key: "content",
    render: (row) => h("div", { class: "memory-content" }, row.content),
  },
  {
    title: "类型",
    key: "type",
    width: 80,
    render: (row) =>
      h(
        NTag,
        { size: "small" },
        { default: () => (row.type === "fact" ? "事实" : "事件") },
      ),
  },
  {
    title: "重要性",
    key: "importance",
    width: 80,
  },
  {
    title: "状态",
    key: "status",
    width: 90,
    render: (row) =>
      h(
        NTag,
        { size: "small", type: row.status === "active" ? "success" : "default" },
        { default: () => (row.status === "active" ? "有效" : "已删除") },
      ),
  },
  {
    title: "更新时间",
    key: "updated_at",
    width: 160,
    render: (row) => new Date(row.updated_at).toLocaleString("zh-CN"),
  },
  {
    title: "操作",
    key: "actions",
    width: 90,
    render: (row) => {
      if (row.status !== "active") {
        return h("span", { class: "memory-disabled" }, "—");
      }
      return h(
        NPopconfirm,
        { onPositiveClick: () => handleDelete(row) },
        {
          trigger: () =>
            h(
              NButton,
              { size: "tiny", quaternary: true, type: "error" },
              { default: () => "删除" },
            ),
          default: () => "删除后下一轮不再命中，确认？",
        },
      );
    },
  },
];

function rowKey(row: MemoryItem): number {
  return row.id;
}
</script>

<template>
  <n-drawer
    :show="show"
    :width="660"
    placement="right"
    @update:show="emit('update:show', $event)"
  >
    <n-drawer-content title="记忆管理" closable>
      <n-space vertical :size="12">
        <n-space align="center" :size="8">
          <n-select
            v-model:value="typeFilter"
            :options="typeOptions"
            size="small"
            style="width: 130px"
          />
          <n-select
            v-model:value="statusFilter"
            :options="statusOptions"
            size="small"
            style="width: 110px"
          />
          <n-button size="small" :loading="loading" @click="load">刷新</n-button>
          <n-button
            size="small"
            type="error"
            quaternary
            @click="clearModal = true"
          >
            清空记忆
          </n-button>
        </n-space>

        <n-alert v-if="errorText" type="error">{{ errorText }}</n-alert>

        <n-data-table
          :columns="columns"
          :data="data.items"
          :loading="loading"
          :row-key="rowKey"
          size="small"
        />

        <n-empty
          v-if="!loading && data.items.length === 0"
          description="没有记忆"
          size="small"
        />

        <n-pagination
          v-if="data.total > 0"
          v-model:page="pageNo"
          :page-count="pageCount"
          :page-size="PAGE_SIZE"
        />
      </n-space>
    </n-drawer-content>
  </n-drawer>

  <n-modal
    v-model:show="clearModal"
    preset="card"
    title="清空记忆"
    style="width: 420px"
  >
    <p class="memory-clear-tip">
      清空后当前用户的有效记忆会全部软删，下一轮不再召回。请输入“清空”确认。
    </p>
    <n-input v-model:value="clearInput" placeholder="请输入 清空" />
    <template #footer>
      <n-space justify="end">
        <n-button @click="clearModal = false">取消</n-button>
        <n-button
          type="error"
          :disabled="!canClear"
          :loading="clearing"
          @click="handleClear"
        >
          确认清空
        </n-button>
      </n-space>
    </template>
  </n-modal>
</template>
