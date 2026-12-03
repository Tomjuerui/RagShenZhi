<script setup lang="ts">
import { NAlert, NButton, NEmpty, NInput, NSpace, useMessage } from "naive-ui";
import { computed, onBeforeUnmount, onMounted, reactive, ref } from "vue";

import { ApiError } from "../api/client";
import {
  askConversation,
  createConversation,
  deleteConversation,
  listConversations,
  listMessages,
  listRefs,
} from "../api/chat";
import { listKbs } from "../api/knowledge";
import ConversationList from "../components/ConversationList.vue";
import MemoryDrawer from "../components/MemoryDrawer.vue";
import MessageStream from "../components/MessageStream.vue";
import RefsPanel from "../components/RefsPanel.vue";
import type {
  ChatMessage,
  Conversation,
  DraftAnswer,
  KB,
  RetrievalRef,
} from "../types";

const SAMPLE_QUESTIONS = [
  "张伟负责哪个项目？",
  "发起星河项目的公司里谁负责财务？",
  "这份文档主要讲了什么？",
];

const message = useMessage();
const kbs = ref<KB[]>([]);
const conversations = ref<Conversation[]>([]);
const activeId = ref<number | null>(null);
const messages = ref<ChatMessage[]>([]);
const olderCursor = ref<number | null>(null);
const hasMore = ref(false);
const loadingMessages = ref(false);
const loadingList = ref(false);
const creating = ref(false);

const draft = ref<DraftAnswer | null>(null);
const draftRefs = ref<RetrievalRef[] | null>(null);
const streaming = ref(false);
let abortController: AbortController | null = null;

const refsCache = reactive(new Map<number, RetrievalRef[]>());
const selectedRefsId = ref<number | null>(null);
const refsLoading = ref(false);
const errorBubble = ref<{ question: string; message: string } | null>(null);
const input = ref("");
const memoryVisible = ref(false);

const panelRefs = computed<RetrievalRef[] | null>(() => {
  if (draft.value) {
    return draftRefs.value;
  }
  if (selectedRefsId.value === null) {
    return null;
  }
  return refsCache.get(selectedRefsId.value) ?? null;
});

const canSend = computed(
  () => activeId.value !== null && !streaming.value && input.value.trim() !== "",
);

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function isAbortError(error: unknown): boolean {
  return (error as { name?: string } | null)?.name === "AbortError";
}

function delay(ms: number): Promise<void> {
  return new Promise((resolve) => window.setTimeout(resolve, ms));
}

async function refreshConversations(): Promise<void> {
  try {
    conversations.value = await listConversations();
  } catch (error) {
    message.error(errorMessage(error));
  }
}

async function loadMessages(before?: number): Promise<void> {
  const conversationId = activeId.value;
  if (conversationId === null) {
    return;
  }
  loadingMessages.value = true;
  try {
    const page = await listMessages(conversationId, before, 20);
    if (activeId.value !== conversationId) {
      return;
    }
    if (before) {
      messages.value = [...page.items, ...messages.value.filter((item) => item.id > 0)];
    } else {
      messages.value = page.items;
      const lastAssistant = [...page.items]
        .reverse()
        .find((item) => item.role === "assistant");
      if (lastAssistant) {
        await selectRefs(lastAssistant.id);
      } else {
        selectedRefsId.value = null;
      }
    }
    olderCursor.value = page.next_before;
    hasMore.value = page.has_more;
  } catch (error) {
    message.error(errorMessage(error));
  } finally {
    loadingMessages.value = false;
  }
}

async function selectRefs(messageId: number): Promise<void> {
  const conversationId = activeId.value;
  if (conversationId === null) {
    return;
  }
  selectedRefsId.value = messageId;
  if (refsCache.has(messageId)) {
    return;
  }
  refsLoading.value = true;
  try {
    const data = await listRefs(conversationId, messageId);
    if (activeId.value === conversationId) {
      refsCache.set(messageId, data.items);
    }
  } catch (error) {
    message.error(errorMessage(error));
  } finally {
    refsLoading.value = false;
  }
}

async function selectConversation(id: number): Promise<void> {
  abortController?.abort();
  abortController = null;
  streaming.value = false;
  activeId.value = id;
  messages.value = [];
  draft.value = null;
  draftRefs.value = null;
  errorBubble.value = null;
  selectedRefsId.value = null;
  refsCache.clear();
  olderCursor.value = null;
  hasMore.value = false;
  await loadMessages();
}

async function handleCreate(kbId: number | null): Promise<void> {
  creating.value = true;
  try {
    const conversation = await createConversation(kbId);
    conversations.value = [conversation, ...conversations.value];
    await selectConversation(conversation.id);
    message.success("会话已创建");
  } catch (error) {
    message.error(errorMessage(error));
  } finally {
    creating.value = false;
  }
}

async function handleDelete(id: number): Promise<void> {
  try {
    await deleteConversation(id);
    conversations.value = conversations.value.filter((item) => item.id !== id);
    if (activeId.value === id) {
      abortController?.abort();
      abortController = null;
      streaming.value = false;
      activeId.value = null;
      messages.value = [];
      draft.value = null;
      draftRefs.value = null;
      errorBubble.value = null;
      selectedRefsId.value = null;
      refsCache.clear();
      if (conversations.value.length > 0) {
        await selectConversation(conversations.value[0].id);
      }
    }
    message.success("会话已删除");
  } catch (error) {
    message.error(errorMessage(error));
  }
}

async function send(questionArg?: string): Promise<void> {
  const conversationId = activeId.value;
  if (conversationId === null || streaming.value) {
    return;
  }
  const question = (questionArg ?? input.value).trim();
  if (!question) {
    return;
  }
  if (question.length > 2000) {
    message.warning("问题不能超过 2000 字");
    return;
  }

  input.value = "";
  errorBubble.value = null;
  selectedRefsId.value = null;
  draftRefs.value = null;
  messages.value.push({
    id: -Date.now(),
    role: "user",
    content: question,
    token_count: 0,
    status: "done",
    created_at: new Date().toISOString(),
  });
  draft.value = { phase: "rewriting", content: "" };
  streaming.value = true;
  const controller = new AbortController();
  abortController = controller;

  try {
    await askConversation(
      conversationId,
      question,
      {
        onState: (state) => {
          if (draft.value) {
            draft.value.phase = state;
          }
        },
        onDelta: (text) => {
          if (!draft.value) {
            return;
          }
          draft.value.content += text;
          draft.value.phase = "generating";
        },
        onRefs: (refs) => {
          draftRefs.value = refs;
        },
        onDone: (payload) => {
          const answer: ChatMessage = {
            id: payload.message_id,
            role: "assistant",
            content: draft.value?.content ?? "",
            token_count: 0,
            status: "done",
            created_at: new Date().toISOString(),
          };
          messages.value.push(answer);
          refsCache.set(answer.id, draftRefs.value ?? []);
          selectedRefsId.value = answer.id;
          draft.value = null;
          draftRefs.value = null;
          void refreshConversations();
        },
        onError: (error) => {
          throw new ApiError(0, error.code, error.message);
        },
      },
      controller.signal,
    );
  } catch (error) {
    if (isAbortError(error)) {
      message.info("已停止生成");
      await delay(600);
      if (activeId.value === conversationId) {
        await loadMessages();
      }
      return;
    }
    errorBubble.value = { question, message: errorMessage(error) };
    message.error(errorMessage(error));
    if (activeId.value === conversationId) {
      await loadMessages();
    }
  } finally {
    if (abortController === controller) {
      abortController = null;
    }
    if (activeId.value === conversationId) {
      streaming.value = false;
      draft.value = null;
      draftRefs.value = null;
    }
  }
}

function stop(): void {
  abortController?.abort();
}

function handleRetry(): void {
  const question = errorBubble.value?.question;
  if (!question || activeId.value === null) {
    return;
  }
  errorBubble.value = null;
  void send(question);
}

function loadOlder(): void {
  if (olderCursor.value === null) {
    return;
  }
  void loadMessages(olderCursor.value);
}

function useSample(question: string): void {
  if (activeId.value === null) {
    message.warning("先新建或选择一个会话");
    return;
  }
  input.value = question;
}

function handleEnter(event: KeyboardEvent): void {
  if (event.isComposing) {
    return; // 中文输入法选词时的 Enter 不发送
  }
  event.preventDefault();
  void send();
}

onMounted(async () => {
  loadingList.value = true;
  try {
    const [kbList, conversationList] = await Promise.all([
      listKbs(),
      listConversations(),
    ]);
    kbs.value = kbList;
    conversations.value = conversationList;
    if (conversationList.length > 0) {
      await selectConversation(conversationList[0].id);
    }
  } catch (error) {
    message.error(errorMessage(error));
  } finally {
    loadingList.value = false;
  }
});

onBeforeUnmount(() => {
  abortController?.abort();
});
</script>

<template>
  <div class="chat-page">
    <header class="page-header">
      <div>
        <h1>对话</h1>
        <p class="subtitle">混合检索 · 流式回答 · 引用审计</p>
      </div>
      <router-link to="/knowledge" class="nav-link">← 知识库</router-link>
    </header>

    <n-alert v-if="kbs.length === 0" type="warning" class="alert">
      还没有知识库，先到
      <router-link to="/knowledge">知识库页</router-link>
      创建并上传文档。
    </n-alert>

    <div class="chat-grid">
      <aside class="chat-sessions">
        <ConversationList
          :conversations="conversations"
          :active-id="activeId"
          :kbs="kbs"
          :loading="loadingList"
          :creating="creating"
          :disabled="streaming"
          @select="selectConversation"
          @create="handleCreate"
          @delete="handleDelete"
        />
        <n-button
          block
          quaternary
          class="sessions-memory"
          @click="memoryVisible = true"
        >
          记忆管理
        </n-button>
      </aside>

      <section class="chat-main">
        <MessageStream
          v-if="activeId !== null"
          :key="activeId"
          :messages="messages"
          :draft="draft"
          :loading="loadingMessages"
          :has-more="hasMore"
          :error="errorBubble"
          @load-older="loadOlder"
          @select-refs="selectRefs"
          @retry="handleRetry"
        />
        <div v-else class="chat-welcome">
          <n-empty description="选择左侧会话，或新建一个开始提问" />
          <p class="sample-title">可以试试：</p>
          <n-space vertical :size="8">
            <n-button
              v-for="question in SAMPLE_QUESTIONS"
              :key="question"
              size="small"
              quaternary
              @click="useSample(question)"
            >
              {{ question }}
            </n-button>
          </n-space>
        </div>

        <div class="chat-input">
          <n-input
            v-model:value="input"
            type="textarea"
            maxlength="2000"
            show-count
            placeholder="输入问题，Enter 发送，Shift+Enter 换行"
            :autosize="{ minRows: 2, maxRows: 5 }"
            :disabled="activeId === null"
            @keydown.enter.exact="handleEnter"
          />
          <div class="chat-actions">
            <n-space align="center" :size="8">
              <n-button
                v-if="streaming"
                type="error"
                quaternary
                @click="stop"
              >
                停止生成
              </n-button>
              <n-button
                type="primary"
                :disabled="!canSend"
                :loading="streaming"
                @click="send()"
              >
                发送
              </n-button>
            </n-space>
          </div>
        </div>
      </section>

      <aside class="chat-refs">
        <RefsPanel
          :refs="panelRefs"
          :loading="refsLoading"
          :streaming="streaming"
        />
      </aside>
    </div>

    <MemoryDrawer v-model:show="memoryVisible" />
  </div>
</template>
