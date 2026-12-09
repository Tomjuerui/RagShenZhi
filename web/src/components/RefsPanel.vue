<script setup lang="ts">
import { NCollapse, NCollapseItem, NEmpty, NSpin, NTag } from "naive-ui";
import { computed } from "vue";

import type { RetrievalRef } from "../types";

const props = defineProps<{
  refs: RetrievalRef[] | null;
  loading: boolean;
  streaming: boolean;
}>();

const items = computed(() => props.refs ?? []);
const isNull = computed(() => props.refs === null);

const vectorRefs = computed(() =>
  items.value.filter((ref) => ref.source_type === "vector"),
);
const entities = computed(() =>
  items.value.filter(
    (ref) => ref.source_type === "graph" && typeof ref.meta.name === "string",
  ),
);
const relations = computed(() =>
  items.value.filter(
    (ref) =>
      ref.source_type === "graph" &&
      typeof ref.meta.source_key === "string",
  ),
);
const memoryRefs = computed(() =>
  items.value.filter((ref) => ref.source_type === "memory"),
);

const groupNames = computed(() => {
  const names: string[] = [];
  if (vectorRefs.value.length > 0) {
    names.push("knowledge");
  }
  const graphCount = entities.value.length + relations.value.length;
  if (graphCount > 0 && graphCount <= 8) {
    names.push("graph"); // 图谱引用通常很多，默认折叠以免淹没有限的知识引用
  }
  if (memoryRefs.value.length > 0) {
    names.push("memory");
  }
  return names;
});

const entityNames = computed(() => {
  const names = new Map<string, string>();
  for (const ref of entities.value) {
    names.set(String(ref.meta.key), String(ref.meta.name));
  }
  return names;
});

function metaString(ref: RetrievalRef, key: string): string {
  const value = ref.meta[key];
  return typeof value === "string" ? value : "";
}

function metaNumber(ref: RetrievalRef, key: string): number | null {
  const value = ref.meta[key];
  return typeof value === "number" ? value : null;
}

function scoreText(ref: RetrievalRef): string {
  return ref.score === null ? "-" : ref.score.toFixed(3);
}

function scoreWidth(ref: RetrievalRef): string {
  const score = ref.score ?? 0;
  return `${Math.round(Math.max(0, Math.min(1, score)) * 100)}%`;
}

function vectorTitle(ref: RetrievalRef): string {
  return metaString(ref, "title") || `文档 #${metaString(ref, "doc_id")}`;
}

function metaPath(ref: RetrievalRef): string {
  const value = ref.meta.section_path;
  return Array.isArray(value)
    ? value.filter((item): item is string => typeof item === "string").join(" / ")
    : "";
}

function locationText(ref: RetrievalRef): string {
  const parts: string[] = [];
  const path = metaPath(ref);
  if (path) {
    parts.push(path);
  }
  const tableNo = metaString(ref, "table_no");
  if (tableNo) {
    const start = metaNumber(ref, "row_start");
    const end = metaNumber(ref, "row_end");
    parts.push(
      start !== null && end !== null
        ? `${tableNo} L${start}-L${end}`
        : tableNo,
    );
  }
  const figureNo = metaString(ref, "figure_no");
  if (figureNo) {
    parts.push(figureNo);
  }
  return parts.join(" · ");
}

function relationLabel(ref: RetrievalRef): string {
  const sourceKey = metaString(ref, "source_key");
  const targetKey = metaString(ref, "target_key");
  const source = entityNames.value.get(sourceKey) ?? sourceKey;
  const target = entityNames.value.get(targetKey) ?? targetKey;
  return `${source} —${metaString(ref, "description") || "关系"}→ ${target}`;
}

function chunkIds(ref: RetrievalRef): number[] {
  const value = ref.meta.chunk_ids;
  return Array.isArray(value)
    ? value.filter((item): item is number => typeof item === "number")
    : [];
}
</script>

<template>
  <div class="refs-panel">
    <div class="refs-head">
      <h3>引用</h3>
      <n-tag v-if="!isNull && items.length > 0" size="tiny" :bordered="false">
        {{ items.length }} 条
      </n-tag>
    </div>

    <div v-if="isNull && streaming" class="refs-hint">
      生成完成后显示引用
    </div>
    <div v-else-if="isNull" class="refs-hint">
      点击助手消息的「引用」查看来源
    </div>
    <div v-else-if="loading" class="refs-loading">
      <n-spin size="small" />
    </div>
    <n-empty
      v-else-if="items.length === 0"
      description="本轮未命中资料"
      size="small"
    />

    <n-collapse
      v-else
      :default-expanded-names="groupNames"
      arrow-placement="right"
      class="refs-collapse"
    >
      <n-collapse-item
        v-if="vectorRefs.length > 0"
        name="knowledge"
        class="refs-group"
      >
        <template #header>
          <span class="refs-group-title">知识</span>
          <span class="refs-group-count">{{ vectorRefs.length }}</span>
        </template>
        <div
          v-for="(ref, index) in vectorRefs"
          :key="ref.id"
          class="ref-item"
        >
          <div class="ref-title">
            K{{ index + 1 }} · {{ vectorTitle(ref) }}
          </div>
          <div class="ref-note">
            切片 #{{ ref.ref_id }}
            <template v-if="metaString(ref, 'doc_id')">
              · 文档 #{{ metaString(ref, "doc_id") }}
            </template>
            <template v-if="locationText(ref)">
              · {{ locationText(ref) }}
            </template>
          </div>
          <div class="ref-score-row">
            <div class="score-bar">
              <div class="score-fill" :style="{ width: scoreWidth(ref) }" />
            </div>
            <span class="ref-score">{{ scoreText(ref) }}</span>
          </div>
        </div>
      </n-collapse-item>

      <n-collapse-item
        v-if="entities.length > 0 || relations.length > 0"
        name="graph"
        class="refs-group"
      >
        <template #header>
          <span class="refs-group-title">图谱</span>
          <span class="refs-group-count">
            {{ entities.length + relations.length }}
          </span>
        </template>
        <div
          v-for="(ref, index) in entities"
          :key="ref.id"
          class="ref-item"
        >
          <div class="ref-title">
            G{{ index + 1 }} · {{ metaString(ref, "name") }}（{{
              metaString(ref, "type")
            }}）
          </div>
          <div v-if="metaString(ref, 'description')" class="ref-desc">
            {{ metaString(ref, "description") }}
          </div>
          <div class="ref-note">
            hop {{ metaString(ref, "hop") }} · score {{ scoreText(ref) }}
          </div>
          <div v-if="chunkIds(ref).length > 0" class="ref-chunks">
            <n-tag
              v-for="chunkId in chunkIds(ref).slice(0, 3)"
              :key="chunkId"
              size="tiny"
              :bordered="false"
            >
              切片 #{{ chunkId }}
            </n-tag>
            <span v-if="chunkIds(ref).length > 3" class="ref-more">
              +{{ chunkIds(ref).length - 3 }}
            </span>
          </div>
        </div>
        <div
          v-for="(ref, index) in relations"
          :key="ref.id"
          class="ref-item"
        >
          <div class="ref-title">
            R{{ index + 1 }} · {{ relationLabel(ref) }}
          </div>
          <div class="ref-note">
            hop {{ metaString(ref, "hop") }} · score {{ scoreText(ref) }}
          </div>
          <div v-if="chunkIds(ref).length > 0" class="ref-chunks">
            <n-tag
              v-for="chunkId in chunkIds(ref).slice(0, 3)"
              :key="chunkId"
              size="tiny"
              :bordered="false"
            >
              切片 #{{ chunkId }}
            </n-tag>
            <span v-if="chunkIds(ref).length > 3" class="ref-more">
              +{{ chunkIds(ref).length - 3 }}
            </span>
          </div>
        </div>
      </n-collapse-item>

      <n-collapse-item
        v-if="memoryRefs.length > 0"
        name="memory"
        class="refs-group"
      >
        <template #header>
          <span class="refs-group-title">记忆</span>
          <span class="refs-group-count">{{ memoryRefs.length }}</span>
        </template>
        <div
          v-for="(ref, index) in memoryRefs"
          :key="ref.id"
          class="ref-item"
        >
          <div class="ref-title">
            M{{ index + 1 }} · {{ metaString(ref, "content") || ref.ref_id }}
          </div>
          <div class="ref-score-row">
            <div class="score-bar">
              <div class="score-fill" :style="{ width: scoreWidth(ref) }" />
            </div>
            <span class="ref-score">{{ scoreText(ref) }}</span>
            <n-tag
              v-if="metaNumber(ref, 'importance') !== null"
              size="tiny"
              :bordered="false"
            >
              重要性 {{ metaNumber(ref, "importance") }}
            </n-tag>
          </div>
        </div>
      </n-collapse-item>
    </n-collapse>
  </div>
</template>
