import { getUserId } from "../utils/user";
import type {
  AskDone,
  AskState,
  Conversation,
  MessagePage,
  RetrievalRef,
  RetrievalRefs,
} from "../types";
import { ApiError, del, get, post } from "./client";

export interface AskHandlers {
  onState?: (state: AskState) => void;
  onDelta?: (text: string) => void;
  onRefs?: (refs: RetrievalRef[]) => void;
  onDone?: (payload: AskDone) => void;
  onError?: (error: { code: string; message: string }) => void;
}

interface ParsedBlock {
  event: string;
  data: string;
}

export function listConversations(): Promise<Conversation[]> {
  return get<Conversation[]>("/conversations");
}

export function createConversation(kbId: number | null): Promise<Conversation> {
  return post<Conversation>("/conversations", { kb_id: kbId });
}

export function deleteConversation(id: number): Promise<void> {
  return del(`/conversations/${id}`);
}

export function listMessages(
  conversationId: number,
  before?: number | null,
  limit = 20,
): Promise<MessagePage> {
  const query = new URLSearchParams({ limit: String(limit) });
  if (before) {
    query.set("before", String(before));
  }
  return get<MessagePage>(`/conversations/${conversationId}/messages?${query}`);
}

export function listRefs(
  conversationId: number,
  messageId: number,
): Promise<RetrievalRefs> {
  return get<RetrievalRefs>(
    `/conversations/${conversationId}/messages/${messageId}/refs`,
  );
}

export function parseSseBlock(block: string): ParsedBlock | null {
  let event = "message";
  const dataLines: string[] = [];
  for (const line of block.split("\n")) {
    if (!line || line.startsWith(":")) {
      continue; // 心跳/注释
    }
    if (line.startsWith("event:")) {
      event = line.slice(6).trim();
    } else if (line.startsWith("data:")) {
      dataLines.push(line.slice(5).trimStart());
    }
  }
  if (dataLines.length === 0) {
    return null;
  }
  return { event, data: dataLines.join("\n") };
}

function dispatchBlock(block: string, handlers: AskHandlers): void {
  const parsed = parseSseBlock(block);
  if (!parsed) {
    return;
  }
  let data: unknown;
  try {
    data = JSON.parse(parsed.data);
  } catch {
    console.warn("忽略无法解析的 SSE 帧", block);
    return;
  }
  if (parsed.event === "state") {
    handlers.onState?.(
      (data as { state: AskState }).state,
    );
  } else if (parsed.event === "delta") {
    handlers.onDelta?.((data as { text: string }).text);
  } else if (parsed.event === "refs") {
    handlers.onRefs?.((data as { refs: RetrievalRef[] }).refs);
  } else if (parsed.event === "done") {
    handlers.onDone?.(data as AskDone);
  } else if (parsed.event === "error") {
    handlers.onError?.(data as { code: string; message: string });
  }
}

export async function askConversation(
  conversationId: number,
  question: string,
  handlers: AskHandlers,
  signal: AbortSignal,
): Promise<void> {
  const response = await fetch(`/api/conversations/${conversationId}/ask`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "X-User-Id": getUserId(),
    },
    body: JSON.stringify({ question }),
    signal,
  });

  if (!response.ok) {
    let payload: { code?: string; message?: string; details?: unknown } = {};
    try {
      payload = await response.json();
    } catch {
      // 非 JSON 错误体，保留状态码
    }
    throw new ApiError(
      response.status,
      payload.code ?? `HTTP_${response.status}`,
      payload.message ?? response.statusText,
      payload.details,
    );
  }
  if (!response.body) {
    throw new ApiError(0, "STREAM_UNAVAILABLE", "当前浏览器不支持流式响应");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) {
        break;
      }
      buffer += decoder.decode(value, { stream: true });
      let index = buffer.indexOf("\n\n");
      while (index >= 0) {
        const block = buffer.slice(0, index);
        buffer = buffer.slice(index + 2);
        dispatchBlock(block, handlers);
        index = buffer.indexOf("\n\n");
      }
    }
    if (buffer.trim()) {
      dispatchBlock(buffer, handlers);
    }
  } finally {
    reader.releaseLock();
  }
}
