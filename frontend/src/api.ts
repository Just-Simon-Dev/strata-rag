import type {
  Chunk,
  ConsolidateResponse,
  EvalCase,
  EvalRunResponse,
  HealthInfo,
  McpLog,
  McpTool,
  MemoryItem,
  MemoryProfileResponse,
  MemoryType,
  RememberResponse,
  RetrievalResponse,
  Source,
  SourceVersion,
  Space,
  SpaceImportResponse,
} from './types';

async function req<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail || `Request failed (${res.status})`);
  }
  return res.json();
}

export const api = {
  health: () => req<HealthInfo>('/api/health'),
  listSpaces: () => req<{ spaces: Space[] }>('/api/spaces'),
  createSpace: (data: { name: string; description: string }) =>
    req<Space>('/api/spaces', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(data),
    }),
  exportSpaceUrl: (spaceId: string) =>
    `/api/spaces/${encodeURIComponent(spaceId)}/export`,
  importSpaceZip: (file: File, targetSpace?: string) => {
    const form = new FormData();
    form.append('file', file);
    if (targetSpace) {
      form.append('target_space', targetSpace);
    }
    return req<SpaceImportResponse>('/api/spaces/import', {
      method: 'POST',
      body: form,
    });
  },
  updateSpace: (
    spaceId: string,
    data: { description?: string; chunk_size?: number; chunk_overlap?: number },
  ) =>
    req<Space>(`/api/spaces/${encodeURIComponent(spaceId)}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(data),
    }),
  deleteSpace: (spaceId: string) =>
    req<{ deleted: string }>(`/api/spaces/${encodeURIComponent(spaceId)}`, {
      method: 'DELETE',
    }),
  listSources: (spaceId: string) =>
    req<{ sources: Source[] }>(`/api/spaces/${encodeURIComponent(spaceId)}/sources`),
  ingestText: (
    spaceId: string,
    data: {
      filename: string;
      text: string;
      tags: string[];
      metadata?: Record<string, unknown>;
    },
  ) =>
    req<{ source: Source; skipped_duplicate: boolean }>(
      `/api/spaces/${encodeURIComponent(spaceId)}/sources/text`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(data),
      },
    ),
  uploadFile: (spaceId: string, file: File, tag = 'general') => {
    const form = new FormData();
    form.append('file', file);
    form.append('tag', tag);
    return req<{ source: Source; skipped_duplicate: boolean }>(
      `/api/spaces/${encodeURIComponent(spaceId)}/sources/upload`,
      { method: 'POST', body: form },
    );
  },
  getChunks: (spaceId: string, sourceId: string) =>
    req<{ chunks: Chunk[] }>(
      `/api/spaces/${encodeURIComponent(spaceId)}/sources/${encodeURIComponent(sourceId)}/chunks`,
    ),
  listVersions: (spaceId: string, sourceId: string) =>
    req<{ versions: SourceVersion[] }>(
      `/api/spaces/${encodeURIComponent(spaceId)}/sources/${encodeURIComponent(sourceId)}/versions`,
    ),
  rollbackVersion: (spaceId: string, sourceId: string, versionId: string) =>
    req<{ source: Source; restored_version: number }>(
      `/api/spaces/${encodeURIComponent(spaceId)}/sources/${encodeURIComponent(sourceId)}/rollback/${encodeURIComponent(versionId)}`,
      { method: 'POST' },
    ),
  deleteSource: (spaceId: string, sourceId: string) =>
    req<{ deleted: string }>(
      `/api/spaces/${encodeURIComponent(spaceId)}/sources/${encodeURIComponent(sourceId)}`,
      { method: 'DELETE' },
    ),
  retrieve: (
    spaceId: string,
    data: {
      query: string;
      spaces?: string[];
      mode: 'hybrid' | 'semantic' | 'bm25';
      top_k: number;
      rerank: boolean;
      expand_context: boolean;
      since?: string;
      until?: string;
    },
  ) =>
    req<RetrievalResponse>(`/api/spaces/${encodeURIComponent(spaceId)}/retrieve`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(data),
    }),
  reindex: (spaceId: string) =>
    req<{ space_id: string; sources: number; chunks: number; memories?: number }>(
      `/api/spaces/${encodeURIComponent(spaceId)}/reindex`,
      { method: 'POST' },
    ),

  // Memories (#6–#10, #12, #17)
  listMemories: (
    spaceId: string,
    opts?: {
      memory_type?: string;
      include_superseded?: boolean;
      include_archived?: boolean;
    },
  ) => {
    const params = new URLSearchParams();
    if (opts?.memory_type && opts.memory_type !== 'all') {
      params.set('memory_type', opts.memory_type);
    }
    if (opts?.include_superseded) params.set('include_superseded', 'true');
    if (opts?.include_archived) params.set('include_archived', 'true');
    const qs = params.toString() ? `?${params.toString()}` : '';
    return req<{ memories: MemoryItem[] }>(
      `/api/spaces/${encodeURIComponent(spaceId)}/memories${qs}`,
    );
  },
  getMemoryProfile: (spaceId: string) =>
    req<MemoryProfileResponse>(
      `/api/spaces/${encodeURIComponent(spaceId)}/memories/profile`,
    ),
  remember: (
    spaceId: string,
    data: {
      fact: string;
      memory_type: MemoryType;
      tags: string[];
      importance: number;
      source_link?: string;
      expires_at?: string;
      on_duplicate?: 'warn' | 'supersede' | 'allow';
    },
  ) =>
    req<RememberResponse>(`/api/spaces/${encodeURIComponent(spaceId)}/memories`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(data),
    }),
  updateMemory: (
    spaceId: string,
    memoryId: string,
    data: {
      fact?: string;
      memory_type?: MemoryType;
      tags?: string[];
      importance?: number;
      source_link?: string;
      archived?: boolean;
      expires_at?: string;
    },
  ) =>
    req<MemoryItem>(
      `/api/spaces/${encodeURIComponent(spaceId)}/memories/${encodeURIComponent(memoryId)}`,
      {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(data),
      },
    ),
  supersedeMemory: (
    spaceId: string,
    memoryId: string,
    data: {
      new_fact: string;
      memory_type?: MemoryType;
      tags?: string[];
      importance?: number;
    },
  ) =>
    req<{ memory: MemoryItem; superseded: MemoryItem }>(
      `/api/spaces/${encodeURIComponent(spaceId)}/memories/${encodeURIComponent(memoryId)}/supersede`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(data),
      },
    ),
  forgetMemory: (spaceId: string, memoryId: string, hard = false) =>
    req<{ id: string; mode: string }>(
      `/api/spaces/${encodeURIComponent(spaceId)}/memories/${encodeURIComponent(memoryId)}?hard=${hard}`,
      { method: 'DELETE' },
    ),
  consolidateMemories: (spaceId: string, olderThanDays = 30) =>
    req<ConsolidateResponse>(
      `/api/spaces/${encodeURIComponent(spaceId)}/memories/consolidate`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ older_than_days: olderThanDays }),
      },
    ),

  // Golden QA Evaluation
  listEvalCases: (spaceId: string) =>
    req<{ cases: EvalCase[] }>(`/api/spaces/${encodeURIComponent(spaceId)}/eval/cases`),
  createEvalCase: (
    spaceId: string,
    data: { question: string; expected_filename: string },
  ) =>
    req<EvalCase>(`/api/spaces/${encodeURIComponent(spaceId)}/eval/cases`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(data),
    }),
  deleteEvalCase: (spaceId: string, caseId: string) =>
    req<{ deleted: string }>(
      `/api/spaces/${encodeURIComponent(spaceId)}/eval/cases/${encodeURIComponent(caseId)}`,
      { method: 'DELETE' },
    ),
  runEval: (
    spaceId: string,
    data: { mode: 'hybrid' | 'semantic' | 'bm25'; top_k: number; rerank: boolean },
  ) =>
    req<EvalRunResponse>(`/api/spaces/${encodeURIComponent(spaceId)}/eval/run`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(data),
    }),

  // MCP
  mcpTools: () => req<{ tools: McpTool[] }>('/api/mcp/tools'),
  updateMcpTool: (
    name: string,
    data: { enabled?: boolean; allowed_spaces?: string[] },
  ) =>
    req<McpTool>(`/api/mcp/tools/${encodeURIComponent(name)}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(data),
    }),
  mcpLogs: () => req<{ logs: McpLog[] }>('/api/mcp/logs'),
  mcpConfig: (spaceId: string) =>
    req<Record<string, unknown>>(`/api/spaces/${encodeURIComponent(spaceId)}/mcp-config`),
};
