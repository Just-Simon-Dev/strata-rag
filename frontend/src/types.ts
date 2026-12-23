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
  reranked?: boolean;
  context_expanded?: boolean;
  context_window?: [number, number];
}

export interface RetrievalResponse {
  space_id: string;
  query: string;
  mode: 'hybrid' | 'semantic' | 'bm25';
  reranked?: boolean;
  context_expanded?: boolean;
  latency_ms: number;
  results: RetrievalHit[];
}

export interface EvalCase {
  id: string;
  space_id: string;
  question: string;
  expected_filename: string;
  created_at: string;
}

export interface EvalCaseResult {
  case_id: string;
  question: string;
  expected_filename: string;
  hit: boolean;
  matched_rank: number | null;
  reciprocal_rank: number;
  top_filenames: string[];
  latency_ms: number;
}

export interface EvalRunResponse {
  space_id: string;
  mode: 'hybrid' | 'semantic' | 'bm25';
  top_k: number;
  rerank: boolean;
  total_cases: number;
  hit_rate: number;
  mrr: number;
  avg_latency_ms: number;
  results: EvalCaseResult[];
}

export interface SpaceImportResponse {
  space: Space;
  created_new_space: boolean;
  imported_sources: number;
  imported_eval_cases: number;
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
  reranker_model?: string;
}
