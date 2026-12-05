import type { MemoryPage } from "../types";
import { del, get } from "./client";

export type MemoryTypeFilter = "all" | "fact" | "event";
export type MemoryStatusFilter = "active" | "deleted" | "all";

export interface MemoryQuery {
  type: MemoryTypeFilter;
  status: MemoryStatusFilter;
  page: number;
  size: number;
}

export function listMemories(query: MemoryQuery): Promise<MemoryPage> {
  const params = new URLSearchParams({
    type: query.type,
    status: query.status,
    page: String(query.page),
    size: String(query.size),
  });
  return get<MemoryPage>(`/memories?${params}`);
}

export function deleteMemory(memoryId: number): Promise<void> {
  return del(`/memories/${memoryId}`);
}

export function clearMemories(): Promise<{ deleted: number }> {
  return del<{ deleted: number }>("/memories", { confirm: "清空" });
}
