import type {
  ChunkPage,
  DocumentItem,
  DocumentProgress,
  GraphView,
  IndexTrigger,
  KB,
} from "../types";
import { del, get, post, upload } from "./client";

export function listKbs(): Promise<KB[]> {
  return get<KB[]>("/kbs");
}

export function createKb(name: string): Promise<KB> {
  return post<KB>("/kbs", { name });
}

export function listDocuments(kbId: number): Promise<DocumentItem[]> {
  return get<DocumentItem[]>(`/kbs/${kbId}/documents`);
}

export function uploadDocument(
  kbId: number,
  file: File,
  index: boolean,
): Promise<DocumentItem> {
  const form = new FormData();
  form.append("file", file);
  form.append("index", String(index));
  return upload<DocumentItem>(`/kbs/${kbId}/documents`, form);
}

export function triggerIndex(docId: number, force: boolean): Promise<IndexTrigger> {
  return post<IndexTrigger>(`/documents/${docId}/index`, {
    types: ["vector", "graph"],
    force,
  });
}

export function listChunks(
  docId: number,
  page: number,
  size = 20,
): Promise<ChunkPage> {
  return get<ChunkPage>(`/documents/${docId}/chunks?page=${page}&size=${size}`);
}

export function getDocumentProgress(docId: number): Promise<DocumentProgress> {
  return get<DocumentProgress>(`/documents/${docId}/progress`);
}

export function getDocumentGraph(docId: number): Promise<GraphView> {
  return get<GraphView>(`/documents/${docId}/graph`);
}

export function deleteDocument(docId: number): Promise<void> {
  return del(`/documents/${docId}`);
}

export function deleteKb(kbId: number): Promise<void> {
  return del(`/kbs/${kbId}`);
}
