<script setup lang="ts">
import { NButton, NEmpty, NPopconfirm, NSelect, NSpace, NSpin, NTag } from "naive-ui";
import { computed, ref, watch } from "vue";

import type { Conversation, KB } from "../types";

const props = defineProps<{
  conversations: Conversation[];
  activeId: number | null;
  kbs: KB[];
  loading: boolean;
  creating: boolean;
  disabled: boolean;
}>();

const emit = defineEmits<{
  select: [id: number];
  create: [kbId: number | null];
  delete: [id: number];
}>();

const newKbId = ref<number | null>(null);
const kbOptions = computed(() =>
  props.kbs.map((kb) => ({ label: kb.name, value: kb.id })),
);

watch(
  () => props.kbs.map((kb) => kb.id).join(","),
  () => {
    if (
      newKbId.value === null ||
      !props.kbs.some((kb) => kb.id === newKbId.value)
    ) {
      newKbId.value = props.kbs[0]?.id ?? null;
    }
  },
  { immediate: true },
);

const kbNames = computed(() => {
  const names = new Map<number, string>();
  for (const kb of props.kbs) {
    names.set(kb.id, kb.name);
  }
  return names;
});

function kbName(kbId: number | null): string {
  return kbId === null ? "" : (kbNames.value.get(kbId) ?? "");
}

function formatTime(value: string): string {
  return new Date(value).toLocaleString("zh-CN", {
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function handleCreate(): void {
  emit("create", newKbId.value);
}
</script>

<template>
  <div class="sessions">
    <div class="sessions-new">
      <n-select
        v-model:value="newKbId"
        :options="kbOptions"
        size="small"
        clearable
        placeholder="不绑定知识库"
        :disabled="disabled"
      />
      <n-button
        size="small"
        type="primary"
        block
        :loading="creating"
        :disabled="disabled"
        @click="handleCreate"
      >
        + 新会话
      </n-button>
    </div>

    <n-spin :show="loading">
      <n-empty
        v-if="!loading && conversations.length === 0"
        description="还没有会话"
        class="sessions-empty"
      />
      <div
        v-for="conversation in conversations"
        :key="conversation.id"
        :class="[
          'session-item',
          { active: conversation.id === activeId, disabled },
        ]"
        role="button"
        tabindex="0"
        @click="!disabled && emit('select', conversation.id)"
        @keydown.enter="!disabled && emit('select', conversation.id)"
      >
        <div class="session-main">
          <span class="session-title">
            {{ conversation.title || "未命名会话" }}
          </span>
          <span class="session-meta">
            <span class="session-time">
              {{ formatTime(conversation.updated_at) }}
            </span>
            <n-tag
              v-if="kbName(conversation.kb_id)"
              size="tiny"
              :bordered="false"
              class="session-kb"
            >
              {{ kbName(conversation.kb_id) }}
            </n-tag>
          </span>
        </div>
        <n-popconfirm
          v-if="!disabled"
          @positive-click="emit('delete', conversation.id)"
        >
          <template #trigger>
            <n-button
              size="tiny"
              quaternary
              type="error"
              @click.stop
            >
              删
            </n-button>
          </template>
          删除后消息与引用不可恢复，确认删除？
        </n-popconfirm>
      </div>
    </n-spin>

    <n-space vertical :size="8" class="sessions-tip">
      <span>会话按更新时间倒序；首个问题会自动生成标题。</span>
    </n-space>
  </div>
</template>
