export interface KB {
  id: number;
  name: string;
  strict: boolean;
  top_k: number;
  min_score: number;
  max_hops: number;
  document_count: number;
  active_count: number;
  failed_count: number;
  created_at: string;
}

export type IndexStatus = "pending" | "running" | "done" | "failed";

export interface DocumentItem {
  id: number;
  kb_id: number;
  title: string;
  embed_status: IndexStatus;
  graph_status: IndexStatus;
  error: string | null;
  retry_count: number;
  source_format?: string | null;
  parse_version?: number;
  active_index_version?: number;
  pipeline_status?: string;
  pipeline_stage?: string | null;
  warnings?: unknown[];
  created_at: string;
  updated_at: string;
}

export interface ChunkItem {
  chunk_id: number;
  content: string;
  token_count: number;
  hit_count: number;
  kind?: string;
  section_path?: string[];
  table_no?: string | null;
  figure_no?: string | null;
  asset_id?: number | null;
  asset_url?: string | null;
  meta?: Record<string, unknown>;
}

export interface ChunkPage {
  items: ChunkItem[];
  total: number;
  page: number;
  size: number;
}

export interface DocumentProgress {
  doc_id: number;
  pipeline_status: string;
  pipeline_stage: string | null;
  active_index_version: number;
  progress: Record<string, unknown>;
  counts: Record<string, unknown>;
  warnings: unknown[];
  error: string | null;
}

export interface IndexTrigger {
  doc_id: number;
  scheduled: boolean;
  embed_status: IndexStatus;
  graph_status: IndexStatus;
  message: string | null;
}

export interface GraphVertex {
  id: string;
  name: string;
  type: string;
  description: string;
  chunk_ids: number[];
}

export interface GraphEdge {
  id: string;
  source: string;
  target: string;
  description: string;
  weight: number;
  chunk_ids: number[];
}

export interface GraphView {
  doc_id: number;
  vertices: GraphVertex[];
  edges: GraphEdge[];
  truncated: boolean;
  vertex_total: number;
  edge_total: number;
}

export interface Conversation {
  id: number;
  kb_id: number | null;
  title: string | null;
  created_at: string;
  updated_at: string;
}

export type MessageStatus = "done" | "partial";

export interface ChatMessage {
  id: number;
  role: "user" | "assistant";
  content: string;
  token_count: number;
  status: MessageStatus;
  created_at: string;
}

export interface MessagePage {
  items: ChatMessage[];
  limit: number;
  has_more: boolean;
  next_before: number | null;
}

export type AskState = "rewriting" | "retrieving" | "generating";

export interface DraftAnswer {
  phase: AskState;
  content: string;
}

export interface AskDone {
  message_id: number;
  usage: { input_tokens: number; output_tokens: number };
  latency_ms: number;
}

export type RefSource = "vector" | "graph" | "memory";

export interface RetrievalRef {
  id: number;
  source_type: RefSource;
  ref_id: string;
  score: number | null;
  meta: Record<string, unknown>;
  created_at: string;
}

export interface RetrievalRefs {
  message_id: number;
  total: number;
  items: RetrievalRef[];
}

export type MemoryType = "fact" | "event";
export type MemoryStatus = "active" | "deleted";

export interface MemoryItem {
  id: number;
  type: MemoryType;
  content: string;
  importance: number;
  status: MemoryStatus;
  source_message_id: number | null;
  created_at: string;
  updated_at: string;
}

export interface MemoryPage {
  items: MemoryItem[];
  total: number;
  page: number;
  size: number;
}
