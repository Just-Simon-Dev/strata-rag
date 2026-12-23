export type MemoryType = 'semantic' | 'episodic' | 'procedural' | 'profile';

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
  memory_count?: number;
  created_at: string;
  updated_at: string;
}

export interface Source {
  id: string;
  space_id: string;
  filename: string;
  source_type: string;
  tag: string;
  tags: string[];
  metadata: Record<string, unknown>;
  size_bytes: number;
  sha256: string;
  chunk_count: number;
  status: string;
  created_at: string;
  updated_at: string;
}

export interface SourceVersion {
  id: string;
  source_id: string;
  space_id: string;
  version_num: number;
  tags: string[];
  metadata: Record<string, unknown>;
  change_summary: string;
  char_length: number;
  created_at: string;
}

export interface Chunk {
  id: string;
  source_id: string;
  space_id: string;
  chunk_index: number;
  heading: string | null;
  content: string;
  token_estimate: number;
  metadata: Record<string, unknown>;
}

export interface RetrievalHit {
  chunk_id: string;
  score: number;
  space_id?: string;
  source_id: string;
  filename: string;
  source_type: string;
  tag: string;
  tags?: string[];
  chunk_index: number;
  heading: string | null;
  content: string;
  token_estimate: number;
  created_at?: string | null;
  updated_at?: string | null;
  source_link?: string | null;
  match_type?: string;
  reranked?: boolean;
  context_expanded?: boolean;
  context_window?: [number, number];
}

export interface RetrievalResponse {
  space_id: string;
  spaces?: string[];
  query: string;
  mode: 'hybrid' | 'semantic' | 'bm25';
  reranked?: boolean;
  context_expanded?: boolean;
  latency_ms: number;
  results: RetrievalHit[];
}

export interface MemoryItem {
  id: string;
  space_id: string;
  fact: string;
  memory_type: MemoryType;
  tags: string[];
  importance: number;
  source_link: string | null;
  metadata: Record<string, unknown>;
  superseded_by: string | null;
  supersedes_id: string | null;
  archived: boolean;
  expires_at: string | null;
  created_at: string;
  updated_at: string;
  score?: number;
  raw_relevance?: number;
  age_days?: number;
}

export interface RememberResponse {
  status: 'stored' | 'superseded' | 'potential_duplicate' | 'exact_duplicate';
  stored: boolean;
  memory?: MemoryItem;
  message?: string;
  similar_memories?: Array<{
    id: string;
    fact: string;
    memory_type: MemoryType;
    similarity: number;
  }>;
  redacted_secrets?: string[];
}

export interface MemoryProfileResponse {
  space_id: string;
  total_active_memories: number;
  profile_count: number;
  core_count: number;
  recent_episodes_count: number;
  summary_markdown: string;
}

export interface ConsolidateResponse {
  space_id: string;
  expired_archived: number;
  duplicates_merged: number;
  episodes_consolidated: number;
  summaries_created: number;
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
  imported_memories?: number;
  imported_eval_cases: number;
}

export interface McpTool {
  name: string;
  description: string;
  enabled: boolean;
  allowed_spaces: string[];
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
  version?: string;
  vector_db: string;
  embedding_model: string;
  reranker_model?: string;
}
