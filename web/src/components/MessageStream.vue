<script setup lang="ts">
import { NButton, NEmpty, NSpace, NSpin, NTag, useMessage } from "naive-ui";
import { nextTick, ref, watch } from "vue";

import type { ChatMessage, DraftAnswer } from "../types";
import { copyText } from "../utils/clipboard";
import MarkdownText from "./MarkdownText.vue";

const props = defineProps<{
  messages: ChatMessage[];
  draft: DraftAnswer | null;
  loading: boolean;
  hasMore: boolean;
  error: { question: string; message: string } | null;
}>();

const emit = defineEmits<{
  "load-older": [];
  "select-refs": [messageId: number];
  retry: [];
}>();

const PHASE_TEXT: Record<string, string> = {
  rewriting: "正在改写问题…",
  retrieving: "正在检索知识库…",
  generating: "正在生成…",
};

const message = useMessage();
const container = ref<HTMLDivElement | null>(null);
const atBottom = ref(true);

function scrollToBottom(smooth = false): void {
  const element = container.value;
  if (!element) {
    return;
  }
  element.scrollTo({
    top: element.scrollHeight,
    behavior: smooth ? "smooth" : "auto",
  });
}

function handleScroll(): void {
  const element = container.value;
  if (!element) {
    return;
  }
  atBottom.value =
    element.scrollHeight - element.scrollTop - element.clientHeight < 80;
}

function formatTime(value: string): string {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) {
    return "";
  }
  const sameDay = date.toDateString() === new Date().toDateString();
  return date.toLocaleString(
    "zh-CN",
    sameDay
      ? { hour: "2-digit", minute: "2-digit" }
      : { month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit" },
  );
}

async function handleCopy(item: ChatMessage): Promise<void> {
  if (await copyText(item.content)) {
    message.success("已复制回答");
  } else {
    message.error("复制失败");
  }
}

watch(
  () => props.messages.at(-1)?.id,
  () => {
    // 刚发出用户消息时强制回到底部，其余情况只在用户原本就贴底时跟随
    if (props.messages.at(-1)?.role === "user") {
      atBottom.value = true;
    }
    if (atBottom.value) {
      void nextTick(() => scrollToBottom());
    }
  },
);

watch(
  () => [props.draft?.content, props.draft?.phase, props.error] as const,
  () => {
    if (atBottom.value) {
      void nextTick(() => scrollToBottom());
    }
  },
);
</script>

<template>
  <div class="messages-wrap">
    <div ref="container" class="chat-messages" @scroll.passive="handleScroll">
      <div v-if="hasMore" class="load-older">
        <n-button size="small" quaternary :loading="loading" @click="emit('load-older')">
          加载更早消息
        </n-button>
      </div>

      <div v-if="loading && messages.length === 0" class="messages-loading">
        <n-spin size="small" /> 加载中…
      </div>

      <n-empty
        v-else-if="messages.length === 0 && !draft && !error"
        description="输入问题开始对话"
        class="messages-empty"
      />

      <div
        v-for="item in messages"
        :key="item.id"
        :class="['bubble', item.role]"
      >
        <div class="bubble-head">
          <span class="bubble-role">{{ item.role === "user" ? "我" : "助手" }}</span>
          <span class="bubble-time">{{ formatTime(item.created_at) }}</span>
        </div>
        <MarkdownText
          v-if="item.role === 'assistant'"
          :content="item.content"
          class="bubble-text"
        />
        <div v-else class="bubble-text">{{ item.content }}</div>
        <div v-if="item.role === 'assistant'" class="bubble-meta">
          <n-tag v-if="item.status === 'partial'" size="tiny" type="warning">
            未完成
          </n-tag>
          <span v-if="item.token_count > 0" class="bubble-stat">
            {{ item.token_count }} tokens
          </span>
          <n-space align="center" :size="4">
            <n-button size="tiny" quaternary @click="handleCopy(item)">
              复制
            </n-button>
            <n-button
              size="tiny"
              quaternary
              @click="emit('select-refs', item.id)"
            >
              引用
            </n-button>
          </n-space>
        </div>
      </div>

      <div v-if="draft" class="bubble assistant">
        <div class="bubble-head">
          <span class="bubble-role">助手</span>
        </div>
        <div v-if="!draft.content" class="bubble-phase">
          <n-spin size="small" />
          {{ PHASE_TEXT[draft.phase] ?? "处理中…" }}
        </div>
        <MarkdownText
          v-else
          :content="draft.content"
          class="bubble-text streaming"
        />
      </div>

      <div v-if="error" class="bubble error">
        <div class="bubble-head">
          <span class="bubble-role">助手</span>
        </div>
        <div class="bubble-text">回答失败：{{ error.message }}</div>
        <n-button size="small" type="error" quaternary @click="emit('retry')">
          重试
        </n-button>
      </div>
    </div>

    <n-button
      v-if="!atBottom"
      class="scroll-bottom"
      circle
      size="small"
      secondary
      @click="scrollToBottom(true)"
    >
      ↓
    </n-button>
  </div>
</template>
