<script setup lang="ts">
import {
  NAlert,
  NButton,
  NCard,
  NDrawer,
  NDrawerContent,
  NEmpty,
  NPagination,
  NSpace,
  NSpin,
  NTag,
  NText,
  useMessage,
} from "naive-ui";
import { computed, ref, watch } from "vue";

import { listChunks } from "../api/knowledge";
import type { ChunkItem, ChunkPage, DocumentItem } from "../types";
import { copyText } from "../utils/clipboard";
import AssetImage from "./AssetImage.vue";

const PAGE_SIZE = 20;

const props = defineProps<{ show: boolean; doc: DocumentItem | null }>();
const emit = defineEmits<{ "update:show": [value: boolean] }>();

const message = useMessage();
const pageNo = ref(1);
const page = ref<ChunkPage>({
  items: [],
  total: 0,
  page: 1,
  size: PAGE_SIZE,
});
const loading = ref(false);
const errorText = ref("");

const pageCount = computed(() =>
  Math.max(1, Math.ceil(page.value.total / PAGE_SIZE)),
);

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

async function handleCopy(chunk: ChunkItem): Promise<void> {
  if (await copyText(chunk.content)) {
    message.success(`已复制切片 #${chunk.chunk_id}`);
  } else {
    message.error("复制失败");
  }
}

async function loadChunks(): Promise<void> {
  if (!props.doc) {
    return;
  }
  loading.value = true;
  try {
    page.value = await listChunks(props.doc.id, pageNo.value, PAGE_SIZE);
    errorText.value = "";
  } catch (error) {
    errorText.value = errorMessage(error);
  } finally {
    loading.value = false;
  }
}

watch(
  () => [props.show, props.doc?.id] as const,
  ([show]) => {
    if (!show || !props.doc) {
      return;
    }
    if (pageNo.value === 1) {
      void loadChunks();
    } else {
      pageNo.value = 1;
    }
  },
  { immediate: true },
);

watch(pageNo, () => {
  if (props.show && props.doc) {
    void loadChunks();
  }
});
</script>

<template>
  <n-drawer
    :show="show"
    :width="720"
    placement="right"
    @update:show="emit('update:show', $event)"
  >
    <n-drawer-content closable>
      <template #header>
        <div class="drawer-heading">
          <div class="drawer-title">
            {{ doc ? `切片 · ${doc.title}` : "切片" }}
          </div>
          <div v-if="page.total > 0" class="drawer-sub">
            共 {{ page.total }} 个切片 · 第 {{ pageNo }}/{{ pageCount }} 页
          </div>
        </div>
      </template>
      <n-spin :show="loading">
        <n-alert v-if="errorText" type="error">{{ errorText }}</n-alert>
        <n-empty
          v-else-if="!loading && page.items.length === 0"
          description="暂无切片，先完成索引"
        />
        <n-space v-else vertical size="large">
          <n-card
            v-for="chunk in page.items"
            :key="chunk.chunk_id"
            size="small"
          >
            <template #header>
              <div class="chunk-head">
                <n-space align="center" size="small">
                  <n-tag size="small" type="info" :bordered="false">
                    #{{ chunk.chunk_id }}
                  </n-tag>
                  <n-tag
                    v-if="chunk.kind"
                    size="small"
                    :type="chunk.kind === 'text' ? 'default' : 'warning'"
                    :bordered="false"
                  >
                    {{ chunk.kind }}
                  </n-tag>
                  <n-tag
                    size="small"
                    :type="chunk.hit_count > 0 ? 'success' : 'default'"
                    :bordered="false"
                  >
                    命中 {{ chunk.hit_count }}
                  </n-tag>
                  <n-text depth="3">{{ chunk.token_count }} tokens</n-text>
                  <n-text v-if="chunk.section_path?.length" depth="3">
                    {{ chunk.section_path.join(" / ") }}
                  </n-text>
                  <n-text v-if="chunk.table_no" depth="3">
                    {{ chunk.table_no }}
                  </n-text>
                  <n-text v-if="chunk.figure_no" depth="3">
                    {{ chunk.figure_no }}
                  </n-text>
                </n-space>
                <n-button size="tiny" quaternary @click="handleCopy(chunk)">
                  复制
                </n-button>
              </div>
            </template>
            <div v-if="chunk.asset_url" class="chunk-figure">
              <AssetImage :src="chunk.asset_url" :alt="chunk.figure_no || '图片'" />
            </div>
            <pre class="chunk-content">{{ chunk.content }}</pre>
          </n-card>
          <n-pagination
            v-if="page.total > 0"
            v-model:page="pageNo"
            :page-count="pageCount"
            :page-size="PAGE_SIZE"
          />
        </n-space>
      </n-spin>
    </n-drawer-content>
  </n-drawer>
</template>
