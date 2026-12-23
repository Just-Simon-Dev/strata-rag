import type {
  Chunk,
  EvalCase,
  EvalRunResponse,
  HealthInfo,
  McpLog,
  McpTool,
  RetrievalResponse,
  Source,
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
    data: { filename: string; text: string; tag: string },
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
  deleteSource: (spaceId: string, sourceId: string) =>
    req<{ deleted: string }>(
      `/api/spaces/${encodeURIComponent(spaceId)}/sources/${encodeURIComponent(sourceId)}`,
      { method: 'DELETE' },
    ),
  retrieve: (
    spaceId: string,
    data: {
      query: string;
      mode: 'hybrid' | 'semantic' | 'bm25';
      top_k: number;
      rerank: boolean;
      expand_context: boolean;
    },
  ) =>
    req<RetrievalResponse>(`/api/spaces/${encodeURIComponent(spaceId)}/retrieve`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(data),
    }),
  reindex: (spaceId: string) =>
    req<{ space_id: string; sources: number; chunks: number }>(
      `/api/spaces/${encodeURIComponent(spaceId)}/reindex`,
      { method: 'POST' },
    ),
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
  mcpTools: () => req<{ tools: McpTool[] }>('/api/mcp/tools'),
  toggleMcpTool: (name: string, enabled: boolean) =>
    req<McpTool>(`/api/mcp/tools/${encodeURIComponent(name)}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ enabled }),
    }),
  mcpLogs: () => req<{ logs: McpLog[] }>('/api/mcp/logs'),
  mcpConfig: (spaceId: string) =>
    req<Record<string, unknown>>(`/api/spaces/${encodeURIComponent(spaceId)}/mcp-config`),
};
