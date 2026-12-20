export interface Space {
  id: string;
  name: string;
  description: string;
  collection_name: string;
  embedding_model: string;
  chunk_size: number;
  chunk_overlap: number;
  source_count: number;
  chunk_count: number;
  created_at: string;
  updated_at: string;
}

export interface Source {
  id: string;
  space_id: string;
  filename: string;
  source_type: string;
  tag: string;
  sha256: string;
  chunk_count: number;
  status: string;
  created_at: string;
  updated_at: string;
}

export interface Chunk {
  id: string;
  source_id: string;
  space_id: string;
  chunk_index: number;
  heading: string | null;
  content: string;
  token_estimate: number;
  metadata: Record<string, string | null>;
}

export interface RetrievalHit {
  chunk_id: string;
  score: number;
  source_id: string;
  filename: string;
  source_type: string;
  tag: string;
  chunk_index: number;
  heading: string | null;
  content: string;
  token_estimate: number;
  match_type?: string;
}

export interface RetrievalResponse {
  space_id: string;
  query: string;
  mode: 'hybrid' | 'semantic' | 'bm25';
  latency_ms: number;
  results: RetrievalHit[];
}

export interface McpTool {
  name: string;
  description: string;
  enabled: boolean;
}

export interface McpLog {
  id: number;
  timestamp: string;
  tool: string;
  space_id: string | null;
  detail: string;
  latency_ms: number;
}

export interface HealthInfo {
  status: string;
  vector_db: string;
  embedding_model: string;
}
