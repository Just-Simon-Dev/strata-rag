import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Archive,
  Brain,
  CheckCircle2,
  Copy,
  Database,
  Download,
  Edit3,
  FileText,
  FlaskConical,
  GitBranch,
  History,
  Layers,
  Moon,
  Plus,
  RefreshCw,
  RotateCcw,
  Search,
  Settings,
  Sparkles,
  Sun,
  Trash2,
  Upload,
  X,
  XCircle,
} from 'lucide-react';
import { api } from './api';
import type {
  Chunk,
  EvalCase,
  EvalCaseResult,
  EvalRunResponse,
  HealthInfo,
  McpLog,
  McpTool,
  MemoryItem,
  MemoryProfileResponse,
  MemoryType,
  RetrievalResponse,
  Source,
  SourceVersion,
  Space,
} from './types';

type Tab = 'documents' | 'memories' | 'retrieve' | 'eval' | 'mcp' | 'settings';

function parseTags(raw: string): string[] {
  return raw
    .split(',')
    .map((t) => t.trim().toLowerCase().replace(/^#/, ''))
    .filter(Boolean);
}

export default function App() {
  const [dark, setDark] = useState(false);
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [spaces, setSpaces] = useState<Space[]>([]);
  const [activeSpaceId, setActiveSpaceId] = useState<string>('');
  const [activeTab, setActiveTab] = useState<Tab>('documents');

  const [sources, setSources] = useState<Source[]>([]);
  const [selectedSourceId, setSelectedSourceId] = useState<string | null>(null);
  const [inspectorMode, setInspectorMode] = useState<'chunks' | 'versions'>('chunks');
  const [chunks, setChunks] = useState<Chunk[]>([]);
  const [versions, setVersions] = useState<SourceVersion[]>([]);
  const [docFilter, setDocFilter] = useState('');
  const [typeFilter, setTypeFilter] = useState('all');

  // Memories tab state (#17)
  const [memories, setMemories] = useState<MemoryItem[]>([]);
  const [memoryProfile, setMemoryProfile] = useState<MemoryProfileResponse | null>(null);
  const [showProfileCard, setShowProfileCard] = useState(false);
  const [memTypeFilter, setMemTypeFilter] = useState<string>('all');
  const [memTextFilter, setMemTextFilter] = useState('');
  const [showHistoryMemories, setShowHistoryMemories] = useState(false);

  const [newFact, setNewFact] = useState('');
  const [newMemType, setNewMemType] = useState<MemoryType>('semantic');
  const [newMemTags, setNewMemTags] = useState('');
  const [newMemImportance, setNewMemImportance] = useState(0.7);
  const [newMemSourceLink, setNewMemSourceLink] = useState('');
  const [newMemExpiresAt, setNewMemExpiresAt] = useState('');

  const [memoryModal, setMemoryModal] = useState<{
    mode: 'edit' | 'supersede';
    item: MemoryItem;
  } | null>(null);
  const [modalFactText, setModalFactText] = useState('');
  const [modalTagsText, setModalTagsText] = useState('');
  const [modalImportance, setModalImportance] = useState(0.7);

  // Retrieve tab state (#5, #11)
  const [query, setQuery] = useState('How does token refresh and rate limiting work?');
  const [mode, setMode] = useState<'hybrid' | 'semantic' | 'bm25'>('hybrid');
  const [topK, setTopK] = useState(5);
  const [rerank, setRerank] = useState(true);
  const [expandContext, setExpandContext] = useState(false);
  const [searchAllSpaces, setSearchAllSpaces] = useState(false);
  const [sinceDate, setSinceDate] = useState('');
  const [untilDate, setUntilDate] = useState('');
  const [retrievalRes, setRetrievalRes] = useState<RetrievalResponse | null>(null);
  const [searching, setSearching] = useState(false);

  // Golden QA Eval state
  const [evalCases, setEvalCases] = useState<EvalCase[]>([]);
  const [evalQuestion, setEvalQuestion] = useState('');
  const [evalExpectedFile, setEvalExpectedFile] = useState('');
  const [evalMode, setEvalMode] = useState<'hybrid' | 'semantic' | 'bm25'>('hybrid');
  const [evalTopK, setEvalTopK] = useState(3);
  const [evalRerank, setEvalRerank] = useState(true);
  const [evalRun, setEvalRun] = useState<EvalRunResponse | null>(null);
  const [runningEval, setRunningEval] = useState(false);

  // MCP state
  const [mcpTools, setMcpTools] = useState<McpTool[]>([]);
  const [mcpLogs, setMcpLogs] = useState<McpLog[]>([]);
  const [mcpConfigJson, setMcpConfigJson] = useState('');

  // Settings state
  const [chunkSize, setChunkSize] = useState(512);
  const [chunkOverlap, setChunkOverlap] = useState(64);

  // Modals
  const [showNewSpace, setShowNewSpace] = useState(false);
  const [newSpaceName, setNewSpaceName] = useState('');
  const [newSpaceDesc, setNewSpaceDesc] = useState('');

  const [showAddSource, setShowAddSource] = useState(false);
  const [noteName, setNoteName] = useState('');
  const [noteTagsInput, setNoteTagsInput] = useState('notes');
  const [noteSourceLink, setNoteSourceLink] = useState('');
  const [noteText, setNoteText] = useState('');

  const [toast, setToast] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const importNewZipRef = useRef<HTMLInputElement>(null);
  const importMergeZipRef = useRef<HTMLInputElement>(null);

  const notify = useCallback((msg: string) => {
    setToast(msg);
    window.setTimeout(() => setToast(null), 3000);
  }, []);

  useEffect(() => {
    document.documentElement.classList.toggle('dark', dark);
  }, [dark]);

  const activeSpace = useMemo(
    () => spaces.find((s) => s.id === activeSpaceId) ?? null,
    [spaces, activeSpaceId],
  );

  const loadSpaces = useCallback(
    async (selectId?: string) => {
      const [{ spaces: list }, h] = await Promise.all([api.listSpaces(), api.health()]);
      setSpaces(list);
      setHealth(h);
      if (selectId && list.some((s) => s.id === selectId)) {
        setActiveSpaceId(selectId);
      } else if (!activeSpaceId && list.length > 0) {
        setActiveSpaceId(list[0].id);
      } else if (activeSpaceId && !list.some((s) => s.id === activeSpaceId)) {
        setActiveSpaceId(list[0]?.id ?? '');
      }
    },
    [activeSpaceId],
  );

  const loadMemories = useCallback(
    async (spaceId: string) => {
      if (!spaceId) {
        setMemories([]);
        setMemoryProfile(null);
        return;
      }
      const [memRes, profRes] = await Promise.all([
        api.listMemories(spaceId, {
          memory_type: memTypeFilter,
          include_superseded: showHistoryMemories,
          include_archived: showHistoryMemories,
        }),
        api.getMemoryProfile(spaceId),
      ]);
      setMemories(memRes.memories);
      setMemoryProfile(profRes);
    },
    [memTypeFilter, showHistoryMemories],
  );

  const loadSpaceDetails = useCallback(async (spaceId: string) => {
    if (!spaceId) {
      setSources([]);
      setChunks([]);
      setVersions([]);
      setEvalCases([]);
      setMcpConfigJson('');
      return;
    }
    const [{ sources: srcList }, { cases: evList }, cfg] = await Promise.all([
      api.listSources(spaceId),
      api.listEvalCases(spaceId),
      api.mcpConfig(spaceId),
    ]);
    setSources(srcList);
    setEvalCases(evList);
    setEvalExpectedFile((prev) =>
      prev && srcList.some((s) => s.filename === prev)
        ? prev
        : srcList[0]?.filename ?? '',
    );
    setMcpConfigJson(JSON.stringify(cfg, null, 2));
    setSelectedSourceId((prev) =>
      prev && srcList.some((s) => s.id === prev) ? prev : srcList[0]?.id ?? null,
    );
  }, []);

  const loadMcp = useCallback(async () => {
    const [t, l] = await Promise.all([api.mcpTools(), api.mcpLogs()]);
    setMcpTools(t.tools);
    setMcpLogs(l.logs);
  }, []);

  useEffect(() => {
    loadSpaces().catch((e) => notify(e.message));
    loadMcp().catch(() => {});
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (!activeSpaceId) return;
    loadSpaceDetails(activeSpaceId).catch((e) => notify(e.message));
    loadMemories(activeSpaceId).catch(() => {});
    setRetrievalRes(null);
    setEvalRun(null);
  }, [activeSpaceId, loadSpaceDetails, loadMemories, notify]);

  useEffect(() => {
    if (!activeSpace) return;
    setChunkSize(activeSpace.chunk_size);
    setChunkOverlap(activeSpace.chunk_overlap);
  }, [activeSpace]);

  useEffect(() => {
    if (!activeSpaceId || !selectedSourceId) {
      setChunks([]);
      setVersions([]);
      return;
    }
    Promise.all([
      api.getChunks(activeSpaceId, selectedSourceId),
      api.listVersions(activeSpaceId, selectedSourceId),
    ])
      .then(([cRes, vRes]) => {
        setChunks(cRes.chunks);
        setVersions(vRes.versions);
      })
      .catch(() => {
        setChunks([]);
        setVersions([]);
      });
  }, [activeSpaceId, selectedSourceId]);

  const filteredSources = useMemo(() => {
    const q = docFilter.trim().toLowerCase();
    return sources.filter((s) => {
      const tagJoin = (s.tags || [s.tag]).join(' ').toLowerCase();
      const matchText = !q || s.filename.toLowerCase().includes(q) || tagJoin.includes(q);
      const matchType = typeFilter === 'all' || s.source_type === typeFilter;
      return matchText && matchType;
    });
  }, [sources, docFilter, typeFilter]);

  const filteredMemories = useMemo(() => {
    const q = memTextFilter.trim().toLowerCase();
    if (!q) return memories;
    return memories.filter(
      (m) =>
        m.fact.toLowerCase().includes(q) ||
        m.tags.some((t) => t.toLowerCase().includes(q)) ||
        (m.source_link && m.source_link.toLowerCase().includes(q)),
    );
  }, [memories, memTextFilter]);

  const totalChunks = useMemo(
    () => sources.reduce((acc, s) => acc + s.chunk_count, 0),
    [sources],
  );

  const evalResultMap = useMemo(() => {
    const map = new Map<string, EvalCaseResult>();
    if (evalRun) {
      for (const r of evalRun.results) {
        map.set(r.case_id, r);
      }
    }
    return map;
  }, [evalRun]);

  async function handleCreateSpace() {
    if (!newSpaceName.trim()) return;
    try {
      const created = await api.createSpace({
        name: newSpaceName.trim(),
        description: newSpaceDesc.trim(),
      });
      setNewSpaceName('');
      setNewSpaceDesc('');
      setShowNewSpace(false);
      await loadSpaces(created.id);
      notify(`Created space "${created.name}"`);
    } catch (e) {
      notify((e as Error).message);
    }
  }

  async function handleDeleteSpace() {
    if (!activeSpace) return;
    if (!window.confirm(`Delete space "${activeSpace.name}" and all its vectors & memories?`)) return;
    try {
      await api.deleteSpace(activeSpace.id);
      notify(`Deleted "${activeSpace.name}"`);
      await loadSpaces();
    } catch (e) {
      notify((e as Error).message);
    }
  }

  async function handleAddNote() {
    if (!activeSpaceId || !noteText.trim()) return;
    try {
      const tags = parseTags(noteTagsInput);
      const metadata: Record<string, unknown> = {};
      if (noteSourceLink.trim()) metadata.source_link = noteSourceLink.trim();

      const res = await api.ingestText(activeSpaceId, {
        filename: noteName.trim() || `note-${Date.now()}.md`,
        tags: tags.length ? tags : ['notes'],
        metadata,
        text: noteText,
      });
      setNoteName('');
      setNoteSourceLink('');
      setNoteText('');
      setShowAddSource(false);
      await Promise.all([loadSpaceDetails(activeSpaceId), loadSpaces(activeSpaceId)]);
      setSelectedSourceId(res.source.id);
      notify(
        res.skipped_duplicate
          ? 'Unchanged document skipped (SHA-256 match)'
          : `Indexed "${res.source.filename}"`,
      );
    } catch (e) {
      notify((e as Error).message);
    }
  }

  async function handleRollbackVersion(versionId: string) {
    if (!activeSpaceId || !selectedSourceId) return;
    try {
      const res = await api.rollbackVersion(activeSpaceId, selectedSourceId, versionId);
      const [cRes, vRes] = await Promise.all([
        api.getChunks(activeSpaceId, selectedSourceId),
        api.listVersions(activeSpaceId, selectedSourceId),
      ]);
      setChunks(cRes.chunks);
      setVersions(vRes.versions);
      await loadSpaceDetails(activeSpaceId);
      notify(`Restored version #${res.restored_version}`);
    } catch (e) {
      notify((e as Error).message);
    }
  }

  async function handleFileUpload(fileList: FileList | null) {
    if (!fileList || !fileList.length || !activeSpaceId) return;
    try {
      for (const file of Array.from(fileList)) {
        const res = await api.uploadFile(activeSpaceId, file, 'upload');
        notify(
          res.skipped_duplicate
            ? `Skipped duplicate: ${file.name}`
            : `Indexed ${file.name} (${res.source.chunk_count} chunks)`,
        );
        setSelectedSourceId(res.source.id);
      }
      await Promise.all([loadSpaceDetails(activeSpaceId), loadSpaces(activeSpaceId)]);
    } catch (e) {
      notify((e as Error).message);
    }
  }

  async function handleDeleteSource(sourceId: string, filename: string) {
    if (!activeSpaceId) return;
    try {
      await api.deleteSource(activeSpaceId, sourceId);
      await Promise.all([loadSpaceDetails(activeSpaceId), loadSpaces(activeSpaceId)]);
      notify(`Removed "${filename}"`);
    } catch (e) {
      notify((e as Error).message);
    }
  }

  async function handleRememberFact(onDuplicate: 'warn' | 'supersede' | 'allow' = 'warn') {
    if (!activeSpaceId || !newFact.trim()) return;
    try {
      const res = await api.remember(activeSpaceId, {
        fact: newFact.trim(),
        memory_type: newMemType,
        tags: parseTags(newMemTags),
        importance: newMemImportance,
        source_link: newMemSourceLink.trim() || undefined,
        expires_at: newMemExpiresAt || undefined,
        on_duplicate: onDuplicate,
      });

      if (res.status === 'potential_duplicate' && res.similar_memories?.length) {
        const top = res.similar_memories[0];
        const replaceIt = window.confirm(
          `Similar memory already exists (${Math.round(top.similarity * 100)}% match):\n\n"${top.fact}"\n\nClick OK to supersede the old memory with your new fact (keeping history), or Cancel to keep as-is.`,
        );
        if (replaceIt) {
          await handleRememberFact('supersede');
        }
        return;
      }

      setNewFact('');
      setNewMemSourceLink('');
      setNewMemExpiresAt('');
      await Promise.all([loadMemories(activeSpaceId), loadSpaces(activeSpaceId)]);
      notify(
        res.status === 'exact_duplicate'
          ? 'Exact fact already stored'
          : res.status === 'superseded'
            ? 'Superseded previous fact with history'
            : 'Saved memory fact',
      );
    } catch (e) {
      notify((e as Error).message);
    }
  }

  async function handleSubmitMemoryModal() {
    if (!activeSpaceId || !memoryModal || !modalFactText.trim()) return;
    try {
      if (memoryModal.mode === 'edit') {
        await api.updateMemory(activeSpaceId, memoryModal.item.id, {
          fact: modalFactText.trim(),
          tags: parseTags(modalTagsText),
          importance: modalImportance,
        });
        notify('Updated memory');
      } else {
        await api.supersedeMemory(activeSpaceId, memoryModal.item.id, {
          new_fact: modalFactText.trim(),
          tags: parseTags(modalTagsText),
          importance: modalImportance,
        });
        notify('Superseded memory (history preserved)');
      }
      setMemoryModal(null);
      await Promise.all([loadMemories(activeSpaceId), loadSpaces(activeSpaceId)]);
    } catch (e) {
      notify((e as Error).message);
    }
  }

  async function handleToggleArchiveMemory(item: MemoryItem) {
    if (!activeSpaceId) return;
    try {
      await api.updateMemory(activeSpaceId, item.id, { archived: !item.archived });
      await Promise.all([loadMemories(activeSpaceId), loadSpaces(activeSpaceId)]);
      notify(item.archived ? 'Restored memory' : 'Archived memory');
    } catch (e) {
      notify((e as Error).message);
    }
  }

  async function handleHardDeleteMemory(item: MemoryItem) {
    if (!activeSpaceId) return;
    if (!window.confirm('Permanently delete this memory fact?')) return;
    try {
      await api.forgetMemory(activeSpaceId, item.id, true);
      await Promise.all([loadMemories(activeSpaceId), loadSpaces(activeSpaceId)]);
      notify('Deleted memory');
    } catch (e) {
      notify((e as Error).message);
    }
  }

  async function handleConsolidate() {
    if (!activeSpaceId) return;
    try {
      const res = await api.consolidateMemories(activeSpaceId, 30);
      await Promise.all([loadMemories(activeSpaceId), loadSpaces(activeSpaceId)]);
      notify(
        `Consolidated: ${res.duplicates_merged} dup(s), ${res.expired_archived} expired, ${res.episodes_consolidated} old episode(s)`,
      );
    } catch (e) {
      notify((e as Error).message);
    }
  }

  async function handleRetrieve() {
    if (!activeSpaceId || !query.trim()) return;
    setSearching(true);
    try {
      const res = await api.retrieve(activeSpaceId, {
        query,
        spaces: searchAllSpaces ? spaces.map((s) => s.id) : undefined,
        mode,
        top_k: topK,
        rerank,
        expand_context: expandContext,
        since: sinceDate || undefined,
        until: untilDate || undefined,
      });
      setRetrievalRes(res);
    } catch (e) {
      notify((e as Error).message);
    } finally {
      setSearching(false);
    }
  }

  async function handleAddEvalCase() {
    if (!activeSpaceId || !evalQuestion.trim() || !evalExpectedFile.trim()) return;
    try {
      await api.createEvalCase(activeSpaceId, {
        question: evalQuestion.trim(),
        expected_filename: evalExpectedFile.trim(),
      });
      setEvalQuestion('');
      await loadSpaceDetails(activeSpaceId);
      notify('Added Golden QA case');
    } catch (e) {
      notify((e as Error).message);
    }
  }

  async function handleDeleteEvalCase(caseId: string) {
    if (!activeSpaceId) return;
    try {
      await api.deleteEvalCase(activeSpaceId, caseId);
      await loadSpaceDetails(activeSpaceId);
      setEvalRun(null);
    } catch (e) {
      notify((e as Error).message);
    }
  }

  async function handleRunEval() {
    if (!activeSpaceId) return;
    setRunningEval(true);
    try {
      const res = await api.runEval(activeSpaceId, {
        mode: evalMode,
        top_k: evalTopK,
        rerank: evalRerank,
      });
      setEvalRun(res);
      notify(
        `Hit@${evalTopK}: ${Math.round(res.hit_rate * 100)}% · MRR: ${res.mrr.toFixed(2)}`,
      );
    } catch (e) {
      notify((e as Error).message);
    } finally {
      setRunningEval(false);
    }
  }

  async function handleImportZip(fileList: FileList | null, targetSpace?: string) {
    if (!fileList || !fileList.length) return;
    const file = fileList[0];
    try {
      const res = await api.importSpaceZip(file, targetSpace);
      await loadSpaces(res.space.id);
      await Promise.all([loadSpaceDetails(res.space.id), loadMemories(res.space.id)]);
      notify(
        `Imported ${res.imported_sources} doc(s), ${res.imported_memories ?? 0} mem(s) into "${res.space.name}"`,
      );
    } catch (e) {
      notify((e as Error).message);
    } finally {
      if (importNewZipRef.current) importNewZipRef.current.value = '';
      if (importMergeZipRef.current) importMergeZipRef.current.value = '';
    }
  }

  function handleExportZip() {
    if (!activeSpace) return;
    window.location.href = api.exportSpaceUrl(activeSpace.id);
    notify(`Downloading strata-${activeSpace.id}.zip`);
  }

  async function handleToggleTool(tool: McpTool) {
    try {
      await api.updateMcpTool(tool.name, { enabled: !tool.enabled });
      await loadMcp();
    } catch (e) {
      notify((e as Error).message);
    }
  }

  async function handleAllowedSpacesBlur(tool: McpTool, rawValue: string) {
    const parsed = parseTags(rawValue);
    if (parsed.join(',') === (tool.allowed_spaces || []).join(',')) return;
    try {
      await api.updateMcpTool(tool.name, { allowed_spaces: parsed });
      await loadMcp();
      notify(
        parsed.length
          ? `Restricted ${tool.name} to: ${parsed.join(', ')}`
          : `${tool.name} allowed in all spaces`,
      );
    } catch (e) {
      notify((e as Error).message);
    }
  }

  async function handleSaveSettings() {
    if (!activeSpaceId) return;
    try {
      await api.updateSpace(activeSpaceId, {
        chunk_size: chunkSize,
        chunk_overlap: chunkOverlap,
      });
      const res = await api.reindex(activeSpaceId);
      await Promise.all([
        loadSpaceDetails(activeSpaceId),
        loadMemories(activeSpaceId),
        loadSpaces(activeSpaceId),
      ]);
      notify(`Re-indexed ${res.sources} doc(s) → ${res.chunks} chunks & ${res.memories ?? 0} mem(s)`);
    } catch (e) {
      notify((e as Error).message);
    }
  }

  function copyMcpConfig() {
    if (!mcpConfigJson) return;
    navigator.clipboard.writeText(mcpConfigJson).catch(() => {});
    notify('Copied mcp_config.json snippet');
  }

  return (
    <div className="flex min-h-screen w-full" style={{ background: 'var(--bg)', color: 'var(--fg)' }}>
      <input
        ref={importNewZipRef}
        type="file"
        accept=".zip"
        className="hidden"
        onChange={(e) => handleImportZip(e.target.files)}
      />
      <input
        ref={importMergeZipRef}
        type="file"
        accept=".zip"
        className="hidden"
        onChange={(e) => handleImportZip(e.target.files, activeSpace?.id)}
      />

      {/* Sidebar */}
      <aside
        className="w-60 shrink-0 flex flex-col border-r"
        style={{ background: 'var(--sidebar)', borderColor: 'var(--border)' }}
      >
        <div
          className="h-14 px-4 flex items-center justify-between border-b"
          style={{ borderColor: 'var(--border)' }}
        >
          <div className="flex items-center gap-2.5">
            <div
              className="w-7 h-7 rounded-lg flex items-center justify-center"
              style={{ background: 'var(--primary)', color: 'var(--primary-fg)' }}
            >
              <Layers className="w-4 h-4" />
            </div>
            <span className="font-semibold text-sm tracking-tight">Strata</span>
          </div>
          <button
            onClick={() => setDark((d) => !d)}
            className="p-1.5 rounded-md border hover:opacity-80 transition"
            style={{ borderColor: 'var(--border)', background: 'var(--card)' }}
            title="Toggle theme"
          >
            {dark ? <Sun className="w-3.5 h-3.5" /> : <Moon className="w-3.5 h-3.5" />}
          </button>
        </div>

        <div className="p-3 flex-1 overflow-y-auto">
          <div className="flex items-center justify-between px-2 mb-2">
            <span
              className="text-xs font-medium uppercase tracking-wider"
              style={{ color: 'var(--muted)' }}
            >
              Spaces
            </span>
            <div className="flex items-center gap-1">
              <button
                onClick={() => importNewZipRef.current?.click()}
                className="text-xs px-1.5 py-0.5 rounded hover:opacity-80 transition"
                style={{ color: 'var(--muted)' }}
                title="Import space from .zip"
              >
                Import
              </button>
              <button
                onClick={() => setShowNewSpace(true)}
                className="text-xs px-1.5 py-0.5 rounded hover:opacity-80 transition flex items-center gap-0.5"
                style={{ color: 'var(--muted)' }}
              >
                <Plus className="w-3 h-3" /> New
              </button>
            </div>
          </div>

          <nav className="space-y-1">
            {spaces.map((s) => {
              const active = s.id === activeSpaceId;
              return (
                <button
                  key={s.id}
                  onClick={() => setActiveSpaceId(s.id)}
                  className="w-full flex items-center justify-between px-2.5 py-2 rounded-lg text-xs border transition"
                  style={{
                    background: active ? 'var(--card)' : 'transparent',
                    borderColor: active ? 'var(--border)' : 'transparent',
                    color: active ? 'var(--fg)' : 'var(--muted)',
                  }}
                >
                  <span className="flex items-center gap-2 min-w-0">
                    <span
                      className="w-1.5 h-1.5 rounded-full shrink-0"
                      style={{ background: active ? 'var(--primary)' : 'var(--border)' }}
                    />
                    <span className="truncate font-medium">{s.name}</span>
                  </span>
                  <span className="font-mono text-[11px]" title="Documents / Active Memories">
                    {s.source_count}d · {s.memory_count ?? 0}m
                  </span>
                </button>
              );
            })}
          </nav>

          <div className="mt-6 pt-4 border-t" style={{ borderColor: 'var(--border)' }}>
            <div className="space-y-1 text-xs">
              <button
                onClick={() => setActiveTab('memories')}
                className="w-full flex items-center gap-2 px-2.5 py-1.5 rounded-md transition"
                style={{ color: 'var(--muted)' }}
              >
                <Brain className="w-3.5 h-3.5" /> Long-Term Memories
              </button>
              <button
                onClick={() => setActiveTab('retrieve')}
                className="w-full flex items-center gap-2 px-2.5 py-1.5 rounded-md transition"
                style={{ color: 'var(--muted)' }}
              >
                <Search className="w-3.5 h-3.5" /> Test Retrieval
              </button>
              <button
                onClick={() => setActiveTab('eval')}
                className="w-full flex items-center gap-2 px-2.5 py-1.5 rounded-md transition"
                style={{ color: 'var(--muted)' }}
              >
                <FlaskConical className="w-3.5 h-3.5" /> Golden QA Eval
              </button>
              <button
                onClick={() => {
                  setActiveTab('mcp');
                  loadMcp();
                }}
                className="w-full flex items-center gap-2 px-2.5 py-1.5 rounded-md transition"
                style={{ color: 'var(--muted)' }}
              >
                <Sparkles className="w-3.5 h-3.5" /> MCP Tools
              </button>
              <button
                onClick={() => setActiveTab('settings')}
                className="w-full flex items-center gap-2 px-2.5 py-1.5 rounded-md transition"
                style={{ color: 'var(--muted)' }}
              >
                <Settings className="w-3.5 h-3.5" /> Space Settings
              </button>
            </div>
          </div>
        </div>

        <div className="p-3 border-t text-xs space-y-2" style={{ borderColor: 'var(--border)' }}>
          <div
            className="flex items-center justify-between px-2.5 py-1.5 rounded-lg border"
            style={{ background: 'var(--card)', borderColor: 'var(--card-border)' }}
          >
            <span className="flex items-center gap-2 font-medium">
              <span
                className="w-2 h-2 rounded-full"
                style={{ background: health ? 'var(--success)' : 'var(--warning)' }}
              />
              {health ? `Strata v${health.version ?? '0.3'}` : 'Connecting…'}
            </span>
            <Database className="w-3.5 h-3.5" style={{ color: 'var(--muted)' }} />
          </div>
          <div className="px-2 truncate font-mono" style={{ color: 'var(--muted)' }}>
            {health?.vector_db ?? 'Qdrant'}
          </div>
        </div>
      </aside>

      {/* Main Content */}
      <main className="flex-1 min-w-0 flex flex-col">
        <header
          className="px-6 pt-5 border-b"
          style={{ background: 'var(--content)', borderColor: 'var(--border)' }}
        >
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div className="min-w-0">
              <div className="flex items-center gap-2.5">
                <h1 className="text-lg font-semibold tracking-tight truncate">
                  {activeSpace?.name ?? 'No space selected'}
                </h1>
                {activeSpace && (
                  <span
                    className="text-xs px-2 py-0.5 rounded-full border font-mono"
                    style={{
                      background: 'var(--card)',
                      borderColor: 'var(--border)',
                      color: 'var(--muted)',
                    }}
                  >
                    {activeSpace.embedding_model}
                  </span>
                )}
              </div>
              <p className="text-xs mt-1" style={{ color: 'var(--muted)' }}>
                {activeSpace?.description || 'Isolated project knowledge & long-term memory space.'}
              </p>
            </div>

            <div className="flex items-center gap-2 shrink-0">
              <button
                onClick={handleExportZip}
                disabled={!activeSpace}
                className="px-3 py-1.5 rounded-lg text-xs font-medium border flex items-center gap-1.5 hover:opacity-80 transition disabled:opacity-40"
                style={{ background: 'var(--card)', borderColor: 'var(--border)' }}
                title="Download space docs, memories & evals as portable .zip"
              >
                <Download className="w-3.5 h-3.5" /> Export
              </button>
              <button
                onClick={copyMcpConfig}
                className="px-3 py-1.5 rounded-lg text-xs font-medium border flex items-center gap-1.5 hover:opacity-80 transition"
                style={{ background: 'var(--card)', borderColor: 'var(--border)' }}
              >
                <Copy className="w-3.5 h-3.5" /> Copy MCP config
              </button>
              <button
                onClick={() => setShowAddSource(true)}
                disabled={!activeSpace}
                className="px-3 py-1.5 rounded-lg text-xs font-medium flex items-center gap-1.5 hover:opacity-90 transition disabled:opacity-40"
                style={{ background: 'var(--primary)', color: 'var(--primary-fg)' }}
              >
                <Plus className="w-3.5 h-3.5" /> Add note
              </button>
            </div>
          </div>

          <div className="flex items-center gap-6 mt-5 -mb-px text-xs font-medium overflow-x-auto">
            {(['documents', 'memories', 'retrieve', 'eval', 'mcp', 'settings'] as Tab[]).map(
              (tab) => {
                const active = activeTab === tab;
                const label =
                  tab === 'documents'
                    ? `Documents (${sources.length})`
                    : tab === 'memories'
                      ? `Memories (${memoryProfile?.total_active_memories ?? activeSpace?.memory_count ?? 0})`
                      : tab === 'retrieve'
                        ? 'Retrieve'
                        : tab === 'eval'
                          ? `Evaluation (${evalCases.length})`
                          : tab === 'mcp'
                            ? 'MCP Tools'
                            : 'Space Settings';
                return (
                  <button
                    key={tab}
                    onClick={() => {
                      setActiveTab(tab);
                      if (tab === 'mcp') loadMcp();
                      if (tab === 'memories' && activeSpaceId) loadMemories(activeSpaceId);
                    }}
                    className="pb-2.5 border-b-2 transition whitespace-nowrap"
                    style={{
                      borderBottomColor: active ? 'var(--primary)' : 'transparent',
                      color: active ? 'var(--fg)' : 'var(--muted)',
                    }}
                  >
                    {label}
                  </button>
                );
              },
            )}
          </div>
        </header>

        <div className="flex-1 p-6 max-w-6xl w-full mx-auto">
          {/* DOCUMENTS TAB */}
          {activeTab === 'documents' && (
            <div className="space-y-5">
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                {[
                  ['Sources', sources.length],
                  ['Chunks', totalChunks],
                  ['Active Memories', memoryProfile?.total_active_memories ?? 0],
                  ['Collection', activeSpace?.collection_name ?? '—'],
                ].map(([label, value]) => (
                  <div
                    key={String(label)}
                    className="p-3.5 rounded-xl border"
                    style={{ background: 'var(--card)', borderColor: 'var(--card-border)' }}
                  >
                    <div className="text-xs" style={{ color: 'var(--muted)' }}>
                      {label}
                    </div>
                    <div className="text-sm font-semibold mt-0.5 truncate font-mono">{value}</div>
                  </div>
                ))}
              </div>

              <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-start">
                <div className="lg:col-span-8 space-y-3">
                  <div className="flex items-center gap-2">
                    <div className="relative flex-1">
                      <Search
                        className="w-3.5 h-3.5 absolute left-3 top-1/2 -translate-y-1/2"
                        style={{ color: 'var(--muted)' }}
                      />
                      <input
                        value={docFilter}
                        onChange={(e) => setDocFilter(e.target.value)}
                        placeholder="Filter by filename or #tag..."
                        className="w-full pl-9 pr-3 py-2 text-xs rounded-lg border outline-none"
                        style={{ background: 'var(--card)', borderColor: 'var(--border)' }}
                      />
                    </div>
                    <select
                      value={typeFilter}
                      onChange={(e) => setTypeFilter(e.target.value)}
                      className="px-2.5 py-2 text-xs rounded-lg border outline-none"
                      style={{ background: 'var(--card)', borderColor: 'var(--border)' }}
                    >
                      <option value="all">All types</option>
                      <option value="MD">Markdown</option>
                      <option value="PDF">PDF</option>
                      <option value="CODE">Code</option>
                      <option value="TXT">Text</option>
                    </select>
                  </div>

                  <div
                    className="rounded-xl border overflow-hidden"
                    style={{ background: 'var(--card)', borderColor: 'var(--border)' }}
                  >
                    <table className="w-full text-left border-collapse text-xs">
                      <thead>
                        <tr
                          className="border-b"
                          style={{ borderColor: 'var(--card-border)', color: 'var(--muted)' }}
                        >
                          <th className="py-2.5 px-4 font-medium">Source & Tags</th>
                          <th className="py-2.5 px-3 font-medium">Updated</th>
                          <th className="py-2.5 px-3 font-medium text-right">Chunks</th>
                          <th className="py-2.5 px-4 font-medium text-right">Action</th>
                        </tr>
                      </thead>
                      <tbody>
                        {filteredSources.length === 0 ? (
                          <tr>
                            <td
                              colSpan={4}
                              className="py-8 text-center"
                              style={{ color: 'var(--muted)' }}
                            >
                              No documents in this space yet.
                            </td>
                          </tr>
                        ) : (
                          filteredSources.map((src) => {
                            const selected = src.id === selectedSourceId;
                            const tagList = src.tags?.length ? src.tags : [src.tag];
                            return (
                              <tr
                                key={src.id}
                                onClick={() => setSelectedSourceId(src.id)}
                                className="border-t cursor-pointer transition"
                                style={{
                                  borderColor: 'var(--card-border)',
                                  background: selected ? 'var(--bg)' : 'transparent',
                                }}
                              >
                                <td className="py-2.5 px-4">
                                  <div className="font-medium flex items-center gap-2">
                                    <FileText className="w-3.5 h-3.5" style={{ color: 'var(--muted)' }} />
                                    <span>{src.filename}</span>
                                    <span
                                      className="px-1.5 py-0.5 rounded border font-mono text-[10px]"
                                      style={{
                                        background: 'var(--bg)',
                                        borderColor: 'var(--border)',
                                        color: 'var(--muted)',
                                      }}
                                    >
                                      {src.source_type}
                                    </span>
                                  </div>
                                  <div className="flex flex-wrap gap-1.5 ml-5 mt-0.5">
                                    {tagList.map((t) => (
                                      <span
                                        key={t}
                                        className="font-mono"
                                        style={{ color: 'var(--muted)' }}
                                      >
                                        #{t}
                                      </span>
                                    ))}
                                  </div>
                                </td>
                                <td className="py-2.5 px-3 font-mono" style={{ color: 'var(--muted)' }}>
                                  {src.updated_at ? src.updated_at.slice(0, 10) : '—'}
                                </td>
                                <td className="py-2.5 px-3 text-right font-mono">{src.chunk_count}</td>
                                <td className="py-2.5 px-4 text-right">
                                  <button
                                    onClick={(e) => {
                                      e.stopPropagation();
                                      handleDeleteSource(src.id, src.filename);
                                    }}
                                    className="p-1 rounded hover:opacity-70"
                                    style={{ color: 'var(--muted)' }}
                                    title="Delete source"
                                  >
                                    <Trash2 className="w-3.5 h-3.5" />
                                  </button>
                                </td>
                              </tr>
                            );
                          })
                        )}
                      </tbody>
                    </table>
                  </div>

                  {/* Dropzone */}
                  <div
                    onDragOver={(e) => e.preventDefault()}
                    onDrop={(e) => {
                      e.preventDefault();
                      handleFileUpload(e.dataTransfer.files);
                    }}
                    onClick={() => fileInputRef.current?.click()}
                    className="rounded-xl border border-dashed px-4 py-5 text-center cursor-pointer transition hover:opacity-90"
                    style={{ background: 'var(--content)', borderColor: 'var(--border)' }}
                  >
                    <input
                      ref={fileInputRef}
                      type="file"
                      multiple
                      accept=".md,.txt,.pdf,.py,.go,.ts,.tsx,.js,.json,.yaml,.yml,.sql,.csv"
                      className="hidden"
                      onChange={(e) => handleFileUpload(e.target.files)}
                    />
                    <div
                      className="flex items-center justify-center gap-2 text-xs"
                      style={{ color: 'var(--muted)' }}
                    >
                      <Upload className="w-3.5 h-3.5" />
                      <span>
                        Drop <strong style={{ color: 'var(--fg)' }}>.md, .pdf, .txt, or code</strong>{' '}
                        files here, or click to upload
                      </span>
                    </div>
                  </div>
                </div>

                {/* Chunk & Version History Inspector (#16) */}
                <div
                  className="lg:col-span-4 rounded-xl border p-4 space-y-3"
                  style={{ background: 'var(--card)', borderColor: 'var(--border)' }}
                >
                  <div
                    className="flex items-center justify-between border-b pb-2.5 text-xs"
                    style={{ borderColor: 'var(--card-border)' }}
                  >
                    <div className="inline-flex rounded-lg border p-0.5" style={{ borderColor: 'var(--border)', background: 'var(--bg)' }}>
                      <button
                        onClick={() => setInspectorMode('chunks')}
                        className="px-2.5 py-1 rounded-md font-medium"
                        style={{
                          background: inspectorMode === 'chunks' ? 'var(--card)' : 'transparent',
                          color: inspectorMode === 'chunks' ? 'var(--fg)' : 'var(--muted)',
                        }}
                      >
                        Chunks ({chunks.length})
                      </button>
                      <button
                        onClick={() => setInspectorMode('versions')}
                        className="px-2.5 py-1 rounded-md font-medium flex items-center gap-1"
                        style={{
                          background: inspectorMode === 'versions' ? 'var(--card)' : 'transparent',
                          color: inspectorMode === 'versions' ? 'var(--fg)' : 'var(--muted)',
                        }}
                      >
                        <History className="w-3 h-3" /> History ({versions.length})
                      </button>
                    </div>
                  </div>

                  {inspectorMode === 'chunks' ? (
                    <div className="space-y-2.5 max-h-[420px] overflow-y-auto pr-1">
                      {chunks.length === 0 ? (
                        <p className="text-xs" style={{ color: 'var(--muted)' }}>
                          Select a source to inspect its extracted chunks.
                        </p>
                      ) : (
                        chunks.map((c) => (
                          <div
                            key={c.id}
                            className="p-3 rounded-lg border text-xs space-y-1.5"
                            style={{ background: 'var(--bg)', borderColor: 'var(--card-border)' }}
                          >
                            <div
                              className="flex items-center justify-between font-mono"
                              style={{ color: 'var(--muted)' }}
                            >
                              <span>chunk #{c.chunk_index + 1}</span>
                              <span>~{c.token_estimate} tok</span>
                            </div>
                            <div className="font-mono whitespace-pre-wrap leading-relaxed">
                              {c.content}
                            </div>
                          </div>
                        ))
                      )}
                    </div>
                  ) : (
                    <div className="space-y-2.5 max-h-[420px] overflow-y-auto pr-1 text-xs">
                      {versions.length === 0 ? (
                        <p style={{ color: 'var(--muted)' }}>
                          No prior edits yet. Partial updates (<span className="font-mono">append_to_note</span> /{' '}
                          <span className="font-mono">update_section</span>) and note overwrites snapshot versions
                          automatically.
                        </p>
                      ) : (
                        versions.map((v) => (
                          <div
                            key={v.id}
                            className="p-3 rounded-lg border space-y-1.5"
                            style={{ background: 'var(--bg)', borderColor: 'var(--card-border)' }}
                          >
                            <div className="flex items-center justify-between">
                              <span className="font-mono font-semibold">v{v.version_num}</span>
                              <button
                                onClick={() => handleRollbackVersion(v.id)}
                                className="inline-flex items-center gap-1 px-2 py-0.5 rounded border hover:opacity-80 font-medium"
                                style={{ background: 'var(--card)', borderColor: 'var(--border)' }}
                              >
                                <RotateCcw className="w-3 h-3" /> Rollback
                              </button>
                            </div>
                            <div style={{ color: 'var(--muted)' }}>{v.change_summary}</div>
                            <div className="font-mono text-[11px]" style={{ color: 'var(--muted)' }}>
                              {new Date(v.created_at).toLocaleString()} · {v.char_length} chars
                            </div>
                          </div>
                        ))
                      )}
                    </div>
                  )}
                </div>
              </div>
            </div>
          )}

          {/* MEMORIES TAB (#6–#10, #12–#15, #17, #18) */}
          {activeTab === 'memories' && (
            <div className="space-y-5">
              {/* Top Stats & Profile Briefing Toggle */}
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                {[
                  ['Active Facts', memoryProfile?.total_active_memories ?? 0],
                  ['Profile Facts', memoryProfile?.profile_count ?? 0],
                  ['Core & Procedural', memoryProfile?.core_count ?? 0],
                  ['Recent Episodes', memoryProfile?.recent_episodes_count ?? 0],
                ].map(([label, value]) => (
                  <div
                    key={String(label)}
                    className="p-3.5 rounded-xl border"
                    style={{ background: 'var(--card)', borderColor: 'var(--card-border)' }}
                  >
                    <div className="text-xs" style={{ color: 'var(--muted)' }}>
                      {label}
                    </div>
                    <div className="text-base font-semibold mt-0.5 font-mono tabular-nums">
                      {value}
                    </div>
                  </div>
                ))}
              </div>

              {/* Remember New Fact Composer */}
              <div
                className="rounded-xl border p-4 space-y-3"
                style={{ background: 'var(--card)', borderColor: 'var(--border)' }}
              >
                <div className="flex flex-col sm:flex-row gap-2">
                  <input
                    value={newFact}
                    onChange={(e) => setNewFact(e.target.value)}
                    onKeyDown={(e) => e.key === 'Enter' && handleRememberFact('warn')}
                    placeholder="Remember an atomic fact, preference, lesson, or episode..."
                    className="flex-1 px-3 py-2 text-xs rounded-lg border outline-none"
                    style={{ background: 'var(--bg)', borderColor: 'var(--border)' }}
                  />
                  <select
                    value={newMemType}
                    onChange={(e) => setNewMemType(e.target.value as MemoryType)}
                    className="px-2.5 py-2 text-xs rounded-lg border font-mono outline-none"
                    style={{ background: 'var(--bg)', borderColor: 'var(--border)' }}
                  >
                    <option value="semantic">semantic</option>
                    <option value="procedural">procedural</option>
                    <option value="episodic">episodic</option>
                    <option value="profile">profile</option>
                  </select>
                  <button
                    onClick={() => handleRememberFact('warn')}
                    disabled={!newFact.trim() || !activeSpace}
                    className="px-4 py-2 rounded-lg text-xs font-medium shrink-0 disabled:opacity-40"
                    style={{ background: 'var(--primary)', color: 'var(--primary-fg)' }}
                  >
                    + Remember
                  </button>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-4 gap-2 text-xs">
                  <input
                    value={newMemTags}
                    onChange={(e) => setNewMemTags(e.target.value)}
                    placeholder="tags: lesson, powershell"
                    className="px-2.5 py-1.5 rounded-lg border font-mono outline-none"
                    style={{ background: 'var(--bg)', borderColor: 'var(--border)' }}
                  />
                  <input
                    value={newMemSourceLink}
                    onChange={(e) => setNewMemSourceLink(e.target.value)}
                    placeholder="source: conversation://..."
                    className="px-2.5 py-1.5 rounded-lg border font-mono outline-none"
                    style={{ background: 'var(--bg)', borderColor: 'var(--border)' }}
                  />
                  <label
                    className="flex items-center gap-2 px-2.5 py-1.5 rounded-lg border"
                    style={{ background: 'var(--bg)', borderColor: 'var(--border)', color: 'var(--muted)' }}
                  >
                    <span>Importance</span>
                    <input
                      type="range"
                      min={0.1}
                      max={1.0}
                      step={0.1}
                      value={newMemImportance}
                      onChange={(e) => setNewMemImportance(Number(e.target.value))}
                      className="flex-1"
                    />
                    <span className="font-mono" style={{ color: 'var(--fg)' }}>
                      {newMemImportance.toFixed(1)}
                    </span>
                  </label>
                  <input
                    type="date"
                    value={newMemExpiresAt}
                    onChange={(e) => setNewMemExpiresAt(e.target.value)}
                    title="Optional expiry date (TTL)"
                    className="px-2.5 py-1.5 rounded-lg border font-mono outline-none"
                    style={{ background: 'var(--bg)', borderColor: 'var(--border)', color: 'var(--muted)' }}
                  />
                </div>
              </div>

              {/* Filter Bar & Actions */}
              <div className="flex flex-wrap items-center justify-between gap-3 text-xs">
                <div className="flex flex-wrap items-center gap-2">
                  <div
                    className="inline-flex rounded-lg border p-0.5"
                    style={{ background: 'var(--card)', borderColor: 'var(--border)' }}
                  >
                    {(['all', 'profile', 'semantic', 'procedural', 'episodic'] as const).map((t) => (
                      <button
                        key={t}
                        onClick={() => setMemTypeFilter(t)}
                        className="px-2.5 py-1 rounded-md capitalize font-medium"
                        style={{
                          background: memTypeFilter === t ? 'var(--bg)' : 'transparent',
                          color: memTypeFilter === t ? 'var(--fg)' : 'var(--muted)',
                        }}
                      >
                        {t}
                      </button>
                    ))}
                  </div>
                  <input
                    value={memTextFilter}
                    onChange={(e) => setMemTextFilter(e.target.value)}
                    placeholder="Filter memories..."
                    className="px-3 py-1.5 rounded-lg border outline-none"
                    style={{ background: 'var(--card)', borderColor: 'var(--border)' }}
                  />
                </div>

                <div className="flex flex-wrap items-center gap-3">
                  <label
                    className="flex items-center gap-1.5 cursor-pointer"
                    style={{ color: 'var(--muted)' }}
                  >
                    <input
                      type="checkbox"
                      checked={showHistoryMemories}
                      onChange={(e) => setShowHistoryMemories(e.target.checked)}
                    />
                    <span>Show superseded & archived</span>
                  </label>
                  <button
                    onClick={() => setShowProfileCard((v) => !v)}
                    className="px-2.5 py-1.5 rounded-lg border font-medium"
                    style={{ background: 'var(--card)', borderColor: 'var(--border)' }}
                  >
                    {showProfileCard ? 'Hide Profile' : 'Preview get_profile()'}
                  </button>
                  <button
                    onClick={handleConsolidate}
                    className="px-2.5 py-1.5 rounded-lg border font-medium flex items-center gap-1"
                    style={{ background: 'var(--card)', borderColor: 'var(--border)' }}
                    title="Expire TTL facts, merge near-duplicates, and summarize 30d+ episodes"
                  >
                    <RefreshCw className="w-3 h-3" /> Consolidate
                  </button>
                </div>
              </div>

              {showProfileCard && memoryProfile && (
                <div
                  className="rounded-xl border p-4 space-y-2"
                  style={{ background: 'var(--card)', borderColor: 'var(--border)' }}
                >
                  <div className="text-xs font-semibold">
                    Session Briefing (<span className="font-mono">get_profile</span> output)
                  </div>
                  <pre
                    className="text-xs font-mono whitespace-pre-wrap leading-relaxed p-3 rounded-lg border"
                    style={{ background: 'var(--bg)', borderColor: 'var(--card-border)', color: 'var(--muted)' }}
                  >
                    {memoryProfile.summary_markdown}
                  </pre>
                </div>
              )}

              {/* Memory Cards */}
              <div className="space-y-2.5">
                {filteredMemories.length === 0 ? (
                  <div
                    className="rounded-xl border py-10 text-center text-xs"
                    style={{ background: 'var(--card)', borderColor: 'var(--border)', color: 'var(--muted)' }}
                  >
                    No memories stored in this view yet. Add one above or call <span className="font-mono">remember()</span> via MCP.
                  </div>
                ) : (
                  filteredMemories.map((m) => {
                    const inactive = Boolean(m.superseded_by || m.archived);
                    return (
                      <div
                        key={m.id}
                        className="p-4 rounded-xl border space-y-2 transition"
                        style={{
                          background: 'var(--card)',
                          borderColor: 'var(--border)',
                          opacity: inactive ? 0.65 : 1,
                        }}
                      >
                        <div className="flex items-start justify-between gap-3">
                          <p className="text-xs leading-relaxed font-medium">{m.fact}</p>
                          <div className="flex items-center gap-1 shrink-0">
                            {!m.superseded_by && (
                              <>
                                <button
                                  onClick={() => {
                                    setMemoryModal({ mode: 'supersede', item: m });
                                    setModalFactText(m.fact);
                                    setModalTagsText(m.tags.join(', '));
                                    setModalImportance(m.importance);
                                  }}
                                  className="p-1.5 rounded border hover:opacity-80"
                                  style={{ background: 'var(--bg)', borderColor: 'var(--border)' }}
                                  title="Supersede with new fact (keeps history)"
                                >
                                  <GitBranch className="w-3.5 h-3.5" />
                                </button>
                                <button
                                  onClick={() => {
                                    setMemoryModal({ mode: 'edit', item: m });
                                    setModalFactText(m.fact);
                                    setModalTagsText(m.tags.join(', '));
                                    setModalImportance(m.importance);
                                  }}
                                  className="p-1.5 rounded border hover:opacity-80"
                                  style={{ background: 'var(--bg)', borderColor: 'var(--border)' }}
                                  title="Edit in place"
                                >
                                  <Edit3 className="w-3.5 h-3.5" />
                                </button>
                              </>
                            )}
                            <button
                              onClick={() => handleToggleArchiveMemory(m)}
                              className="p-1.5 rounded border hover:opacity-80"
                              style={{ background: 'var(--bg)', borderColor: 'var(--border)' }}
                              title={m.archived ? 'Restore archived memory' : 'Archive (soft-delete)'}
                            >
                              <Archive className="w-3.5 h-3.5" />
                            </button>
                            <button
                              onClick={() => handleHardDeleteMemory(m)}
                              className="p-1.5 rounded border hover:opacity-80"
                              style={{ background: 'var(--bg)', borderColor: 'var(--border)', color: 'var(--danger)' }}
                              title="Hard delete"
                            >
                              <Trash2 className="w-3.5 h-3.5" />
                            </button>
                          </div>
                        </div>

                        <div
                          className="flex flex-wrap items-center gap-2 text-[11px] font-mono"
                          style={{ color: 'var(--muted)' }}
                        >
                          <span
                            className="px-1.5 py-0.5 rounded border"
                            style={{ background: 'var(--bg)', borderColor: 'var(--border)', color: 'var(--fg)' }}
                          >
                            {m.memory_type}
                          </span>
                          <span>imp:{m.importance.toFixed(2)}</span>
                          {m.tags.map((t) => (
                            <span key={t}>#{t}</span>
                          ))}
                          <span>· {m.updated_at.slice(0, 10)}</span>
                          {m.expires_at && <span>· expires {m.expires_at.slice(0, 10)}</span>}
                          {m.source_link && (
                            <span className="truncate max-w-xs" style={{ color: 'var(--accent)' }}>
                              · {m.source_link}
                            </span>
                          )}
                          {m.supersedes_id && <span>· supersedes {m.supersedes_id.slice(0, 8)}</span>}
                          {m.superseded_by && (
                            <span style={{ color: 'var(--warning)' }}>
                              · superseded by {m.superseded_by.slice(0, 8)}
                            </span>
                          )}
                          {m.archived && <span style={{ color: 'var(--warning)' }}>· archived</span>}
                        </div>
                      </div>
                    );
                  })
                )}
              </div>
            </div>
          )}

          {/* RETRIEVE TAB (#5, #11) */}
          {activeTab === 'retrieve' && (
            <div className="space-y-5">
              <div
                className="rounded-xl border p-4 space-y-3"
                style={{ background: 'var(--card)', borderColor: 'var(--border)' }}
              >
                <div className="flex items-center gap-2">
                  <input
                    value={query}
                    onChange={(e) => setQuery(e.target.value)}
                    onKeyDown={(e) => e.key === 'Enter' && handleRetrieve()}
                    placeholder="Ask or search inside this space..."
                    className="flex-1 px-3 py-2 text-sm rounded-lg border outline-none"
                    style={{ background: 'var(--bg)', borderColor: 'var(--border)' }}
                  />
                  <button
                    onClick={handleRetrieve}
                    disabled={searching || !activeSpace}
                    className="px-4 py-2 rounded-lg text-xs font-medium shrink-0 disabled:opacity-50"
                    style={{ background: 'var(--primary)', color: 'var(--primary-fg)' }}
                  >
                    {searching ? 'Searching…' : 'Run query'}
                  </button>
                </div>

                <div className="flex flex-wrap items-center justify-between gap-3 text-xs">
                  <div className="flex flex-wrap items-center gap-3">
                    <div
                      className="inline-flex rounded-lg border p-0.5"
                      style={{ background: 'var(--bg)', borderColor: 'var(--border)' }}
                    >
                      {(['hybrid', 'semantic', 'bm25'] as const).map((m) => (
                        <button
                          key={m}
                          onClick={() => setMode(m)}
                          className="px-2.5 py-1 rounded-md capitalize transition font-medium"
                          style={{
                            background: mode === m ? 'var(--card)' : 'transparent',
                            color: mode === m ? 'var(--fg)' : 'var(--muted)',
                          }}
                        >
                          {m}
                        </button>
                      ))}
                    </div>

                    <div className="flex items-center gap-1.5" style={{ color: 'var(--muted)' }}>
                      <span>Since</span>
                      <input
                        type="date"
                        value={sinceDate}
                        onChange={(e) => setSinceDate(e.target.value)}
                        className="px-2 py-0.5 rounded border font-mono"
                        style={{ background: 'var(--bg)', borderColor: 'var(--border)', color: 'var(--fg)' }}
                      />
                      <span>Until</span>
                      <input
                        type="date"
                        value={untilDate}
                        onChange={(e) => setUntilDate(e.target.value)}
                        className="px-2 py-0.5 rounded border font-mono"
                        style={{ background: 'var(--bg)', borderColor: 'var(--border)', color: 'var(--fg)' }}
                      />
                    </div>
                  </div>

                  <div className="flex flex-wrap items-center gap-4" style={{ color: 'var(--muted)' }}>
                    <label className="flex items-center gap-1.5 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={searchAllSpaces}
                        onChange={(e) => setSearchAllSpaces(e.target.checked)}
                      />
                      <span>All spaces</span>
                    </label>
                    <label className="flex items-center gap-1.5 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={rerank}
                        onChange={(e) => setRerank(e.target.checked)}
                      />
                      <span>Rerank</span>
                    </label>
                    <label className="flex items-center gap-1.5 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={expandContext}
                        onChange={(e) => setExpandContext(e.target.checked)}
                      />
                      <span>Context ±1</span>
                    </label>
                    <label className="flex items-center gap-1.5">
                      Top-K
                      <select
                        value={topK}
                        onChange={(e) => setTopK(Number(e.target.value))}
                        className="px-1.5 py-0.5 rounded border font-mono"
                        style={{
                          background: 'var(--bg)',
                          borderColor: 'var(--border)',
                          color: 'var(--fg)',
                        }}
                      >
                        <option value={3}>3</option>
                        <option value={5}>5</option>
                        <option value={10}>10</option>
                      </select>
                    </label>
                    {retrievalRes && (
                      <span className="font-mono" style={{ color: 'var(--success)' }}>
                        {retrievalRes.latency_ms} ms
                      </span>
                    )}
                  </div>
                </div>
              </div>

              <div className="space-y-3">
                {retrievalRes?.results.length === 0 && (
                  <p className="text-xs text-center py-6" style={{ color: 'var(--muted)' }}>
                    No matching chunks found.
                  </p>
                )}
                {retrievalRes?.results.map((hit, i) => (
                  <div
                    key={`${hit.space_id}-${hit.chunk_id}`}
                    className="p-4 rounded-xl border space-y-2"
                    style={{ background: 'var(--card)', borderColor: 'var(--border)' }}
                  >
                    <div className="flex items-center justify-between gap-3 text-xs">
                      <div className="flex items-center gap-2 min-w-0 flex-wrap">
                        <span className="font-mono" style={{ color: 'var(--muted)' }}>
                          #{i + 1}
                        </span>
                        {hit.space_id && (searchAllSpaces || hit.space_id !== activeSpaceId) && (
                          <span
                            className="px-1.5 py-0.5 rounded border font-mono"
                            style={{
                              background: 'var(--bg)',
                              borderColor: 'var(--border)',
                              color: 'var(--fg)',
                            }}
                          >
                            {hit.space_id}
                          </span>
                        )}
                        <span className="font-semibold truncate">{hit.filename}</span>
                        <span
                          className="px-1.5 py-0.5 rounded border font-mono"
                          style={{
                            background: 'var(--bg)',
                            borderColor: 'var(--border)',
                            color: 'var(--muted)',
                          }}
                        >
                          {hit.match_type ?? hit.source_type}
                        </span>
                        {hit.tags?.map((t) => (
                          <span key={t} className="font-mono" style={{ color: 'var(--muted)' }}>
                            #{t}
                          </span>
                        ))}
                        {hit.updated_at && (
                          <span className="font-mono" style={{ color: 'var(--muted)' }}>
                            · {hit.updated_at.slice(0, 10)}
                          </span>
                        )}
                        {hit.reranked && (
                          <span
                            className="px-1.5 py-0.5 rounded border font-mono"
                            style={{
                              background: 'var(--bg)',
                              borderColor: 'var(--border)',
                              color: 'var(--accent)',
                            }}
                          >
                            reranked
                          </span>
                        )}
                        {hit.context_expanded && hit.context_window && (
                          <span
                            className="px-1.5 py-0.5 rounded border font-mono"
                            style={{
                              background: 'var(--bg)',
                              borderColor: 'var(--border)',
                              color: 'var(--muted)',
                            }}
                          >
                            chunks #{hit.context_window[0] + 1}–#{hit.context_window[1] + 1}
                          </span>
                        )}
                      </div>
                      <div className="flex items-center gap-2 shrink-0">
                        <div
                          className="w-16 h-1.5 rounded-full overflow-hidden"
                          style={{ background: 'var(--bg)' }}
                        >
                          <div
                            className="h-full rounded-full"
                            style={{
                              width: `${Math.min(100, Math.round(hit.score * 100))}%`,
                              background: 'var(--primary)',
                            }}
                          />
                        </div>
                        <span className="font-mono">{hit.score.toFixed(2)}</span>
                      </div>
                    </div>
                    <p
                      className="text-xs font-mono whitespace-pre-wrap leading-relaxed"
                      style={{ color: 'var(--muted)' }}
                    >
                      {hit.content}
                    </p>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* GOLDEN QA EVALUATION TAB */}
          {activeTab === 'eval' && (
            <div className="space-y-5">
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                {[
                  [
                    `Hit@${evalRun?.top_k ?? evalTopK}`,
                    evalRun ? `${Math.round(evalRun.hit_rate * 100)}%` : '—',
                  ],
                  ['MRR', evalRun ? evalRun.mrr.toFixed(3) : '—'],
                  ['Avg Latency', evalRun ? `${evalRun.avg_latency_ms} ms` : '—'],
                  ['Golden Cases', evalCases.length],
                ].map(([label, value]) => (
                  <div
                    key={String(label)}
                    className="p-3.5 rounded-xl border"
                    style={{ background: 'var(--card)', borderColor: 'var(--card-border)' }}
                  >
                    <div className="text-xs" style={{ color: 'var(--muted)' }}>
                      {label}
                    </div>
                    <div className="text-base font-semibold mt-0.5 font-mono tabular-nums">
                      {value}
                    </div>
                  </div>
                ))}
              </div>

              <div
                className="rounded-xl border p-4 space-y-4"
                style={{ background: 'var(--card)', borderColor: 'var(--border)' }}
              >
                <div className="flex flex-wrap items-center justify-between gap-3 text-xs">
                  <div className="flex flex-wrap items-center gap-3">
                    <div
                      className="inline-flex rounded-lg border p-0.5"
                      style={{ background: 'var(--bg)', borderColor: 'var(--border)' }}
                    >
                      {(['hybrid', 'semantic', 'bm25'] as const).map((m) => (
                        <button
                          key={m}
                          onClick={() => setEvalMode(m)}
                          className="px-2.5 py-1 rounded-md capitalize transition font-medium"
                          style={{
                            background: evalMode === m ? 'var(--card)' : 'transparent',
                            color: evalMode === m ? 'var(--fg)' : 'var(--muted)',
                          }}
                        >
                          {m}
                        </button>
                      ))}
                    </div>
                    <label className="flex items-center gap-1.5" style={{ color: 'var(--muted)' }}>
                      Top-K
                      <select
                        value={evalTopK}
                        onChange={(e) => setEvalTopK(Number(e.target.value))}
                        className="px-1.5 py-0.5 rounded border font-mono"
                        style={{
                          background: 'var(--bg)',
                          borderColor: 'var(--border)',
                          color: 'var(--fg)',
                        }}
                      >
                        <option value={1}>1</option>
                        <option value={3}>3</option>
                        <option value={5}>5</option>
                        <option value={10}>10</option>
                      </select>
                    </label>
                    <label
                      className="flex items-center gap-1.5 cursor-pointer"
                      style={{ color: 'var(--muted)' }}
                    >
                      <input
                        type="checkbox"
                        checked={evalRerank}
                        onChange={(e) => setEvalRerank(e.target.checked)}
                      />
                      <span>Cross-Encoder Rerank</span>
                    </label>
                  </div>

                  <button
                    onClick={handleRunEval}
                    disabled={runningEval || evalCases.length === 0}
                    className="px-4 py-1.5 rounded-lg text-xs font-medium disabled:opacity-40"
                    style={{ background: 'var(--primary)', color: 'var(--primary-fg)' }}
                  >
                    {runningEval ? 'Running…' : 'Run evaluation'}
                  </button>
                </div>

                <div
                  className="pt-3 border-t flex flex-col sm:flex-row gap-2 text-xs"
                  style={{ borderColor: 'var(--card-border)' }}
                >
                  <input
                    value={evalQuestion}
                    onChange={(e) => setEvalQuestion(e.target.value)}
                    onKeyDown={(e) => e.key === 'Enter' && handleAddEvalCase()}
                    placeholder="New benchmark question (e.g. How are refresh tokens rotated?)"
                    className="flex-1 px-3 py-2 rounded-lg border outline-none"
                    style={{ background: 'var(--bg)', borderColor: 'var(--border)' }}
                  />
                  {sources.length > 0 ? (
                    <select
                      value={evalExpectedFile}
                      onChange={(e) => setEvalExpectedFile(e.target.value)}
                      className="sm:w-56 px-2.5 py-2 rounded-lg border font-mono outline-none"
                      style={{ background: 'var(--bg)', borderColor: 'var(--border)' }}
                    >
                      {sources.map((s) => (
                        <option key={s.id} value={s.filename}>
                          {s.filename}
                        </option>
                      ))}
                    </select>
                  ) : (
                    <input
                      value={evalExpectedFile}
                      onChange={(e) => setEvalExpectedFile(e.target.value)}
                      placeholder="expected-source.md"
                      className="sm:w-52 px-3 py-2 rounded-lg border font-mono outline-none"
                      style={{ background: 'var(--bg)', borderColor: 'var(--border)' }}
                    />
                  )}
                  <button
                    onClick={handleAddEvalCase}
                    disabled={!evalQuestion.trim() || !evalExpectedFile.trim()}
                    className="px-3 py-2 rounded-lg border font-medium shrink-0 disabled:opacity-40"
                    style={{ background: 'var(--bg)', borderColor: 'var(--border)' }}
                  >
                    + Add case
                  </button>
                </div>
              </div>

              <div
                className="rounded-xl border overflow-hidden"
                style={{ background: 'var(--card)', borderColor: 'var(--border)' }}
              >
                <table className="w-full text-left border-collapse text-xs">
                  <thead>
                    <tr
                      className="border-b"
                      style={{ borderColor: 'var(--card-border)', color: 'var(--muted)' }}
                    >
                      <th className="py-2.5 px-4 font-medium">Question</th>
                      <th className="py-2.5 px-3 font-medium">Expected Source</th>
                      <th className="py-2.5 px-3 font-medium text-center">Rank</th>
                      <th className="py-2.5 px-3 font-medium text-right">RR</th>
                      <th className="py-2.5 px-4 font-medium text-right">Action</th>
                    </tr>
                  </thead>
                  <tbody>
                    {evalCases.length === 0 ? (
                      <tr>
                        <td
                          colSpan={5}
                          className="py-8 text-center"
                          style={{ color: 'var(--muted)' }}
                        >
                          Add a few (question → expected source) pairs above to benchmark retrieval quality.
                        </td>
                      </tr>
                    ) : (
                      evalCases.map((c) => {
                        const r = evalResultMap.get(c.id);
                        return (
                          <tr
                            key={c.id}
                            className="border-t"
                            style={{ borderColor: 'var(--card-border)' }}
                          >
                            <td className="py-3 px-4">
                              <div className="font-medium">{c.question}</div>
                              {r && r.top_filenames.length > 0 && (
                                <div
                                  className="font-mono mt-0.5 truncate max-w-md"
                                  style={{ color: 'var(--muted)' }}
                                >
                                  top: {r.top_filenames.join(', ')} ({r.latency_ms}ms)
                                </div>
                              )}
                            </td>
                            <td className="py-3 px-3 font-mono">{c.expected_filename}</td>
                            <td className="py-3 px-3 text-center font-mono">
                              {!r ? (
                                <span style={{ color: 'var(--muted)' }}>—</span>
                              ) : r.hit ? (
                                <span
                                  className="inline-flex items-center gap-1 font-semibold"
                                  style={{ color: 'var(--success)' }}
                                >
                                  <CheckCircle2 className="w-3.5 h-3.5" /> #{r.matched_rank}
                                </span>
                              ) : (
                                <span
                                  className="inline-flex items-center gap-1"
                                  style={{ color: 'var(--danger)' }}
                                >
                                  <XCircle className="w-3.5 h-3.5" /> Miss
                                </span>
                              )}
                            </td>
                            <td className="py-3 px-3 text-right font-mono tabular-nums">
                              {r ? r.reciprocal_rank.toFixed(2) : '—'}
                            </td>
                            <td className="py-3 px-4 text-right">
                              <button
                                onClick={() => handleDeleteEvalCase(c.id)}
                                className="p-1 rounded hover:opacity-70"
                                style={{ color: 'var(--muted)' }}
                                title="Delete case"
                              >
                                <Trash2 className="w-3.5 h-3.5" />
                              </button>
                            </td>
                          </tr>
                        );
                      })
                    )}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {/* MCP TOOLS TAB (#15 space-restricted permissions) */}
          {activeTab === 'mcp' && (
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
              <div
                className="lg:col-span-6 rounded-xl border overflow-hidden"
                style={{ background: 'var(--card)', borderColor: 'var(--border)' }}
              >
                <div
                  className="px-4 py-3 border-b flex items-center justify-between text-xs"
                  style={{ borderColor: 'var(--card-border)' }}
                >
                  <span className="font-semibold">Exposed MCP Tools ({mcpTools.length})</span>
                  <span style={{ color: 'var(--muted)' }}>Toggle & optional space allowlist</span>
                </div>
                <div className="max-h-[560px] overflow-y-auto">
                  {mcpTools.map((tool) => (
                    <div
                      key={tool.name}
                      className="px-4 py-3 border-t space-y-2"
                      style={{ borderColor: 'var(--card-border)' }}
                    >
                      <div className="flex items-center justify-between gap-3">
                        <div className="min-w-0">
                          <div className="text-xs font-mono font-semibold">{tool.name}</div>
                          <div className="text-xs mt-0.5" style={{ color: 'var(--muted)' }}>
                            {tool.description}
                          </div>
                        </div>
                        <button
                          onClick={() => handleToggleTool(tool)}
                          className="w-8 h-4 rounded-full p-0.5 transition shrink-0 flex items-center"
                          style={{
                            background: tool.enabled ? 'var(--primary)' : 'var(--border)',
                            justifyContent: tool.enabled ? 'flex-end' : 'flex-start',
                          }}
                        >
                          <span
                            className="w-3 h-3 rounded-full block"
                            style={{ background: 'var(--card)' }}
                          />
                        </button>
                      </div>
                      {tool.enabled && (
                        <div className="flex items-center gap-2 text-[11px]">
                          <span style={{ color: 'var(--muted)' }}>Allowed spaces:</span>
                          <input
                            defaultValue={(tool.allowed_spaces || []).join(', ')}
                            onBlur={(e) => handleAllowedSpacesBlur(tool, e.target.value)}
                            placeholder="all spaces (or e.g. memory)"
                            className="flex-1 px-2 py-1 rounded border font-mono outline-none"
                            style={{ background: 'var(--bg)', borderColor: 'var(--border)' }}
                          />
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              </div>

              <div className="lg:col-span-6 space-y-4">
                <div
                  className="rounded-xl border overflow-hidden"
                  style={{ background: 'var(--card)', borderColor: 'var(--border)' }}
                >
                  <div
                    className="px-4 py-2.5 border-b flex items-center justify-between text-xs"
                    style={{ borderColor: 'var(--card-border)' }}
                  >
                    <span className="font-semibold">mcp_config.json snippet</span>
                    <button
                      onClick={copyMcpConfig}
                      className="hover:underline"
                      style={{ color: 'var(--accent)' }}
                    >
                      Copy
                    </button>
                  </div>
                  <pre className="p-4 text-xs font-mono overflow-x-auto leading-relaxed">
                    {mcpConfigJson || '{}'}
                  </pre>
                </div>

                <div
                  className="rounded-xl border overflow-hidden"
                  style={{ background: 'var(--card)', borderColor: 'var(--border)' }}
                >
                  <div
                    className="px-4 py-2.5 border-b flex items-center justify-between text-xs"
                    style={{ borderColor: 'var(--card-border)' }}
                  >
                    <span className="font-semibold">Recent MCP Calls</span>
                    <button
                      onClick={loadMcp}
                      className="flex items-center gap-1"
                      style={{ color: 'var(--muted)' }}
                    >
                      <RefreshCw className="w-3 h-3" /> Refresh
                    </button>
                  </div>
                  <div className="text-xs font-mono divide-y max-h-72 overflow-y-auto" style={{ borderColor: 'var(--card-border)' }}>
                    {mcpLogs.length === 0 ? (
                      <div className="px-4 py-6 text-center" style={{ color: 'var(--muted)' }}>
                        No MCP calls logged yet. Connect an agent using the snippet above.
                      </div>
                    ) : (
                      mcpLogs.map((log) => (
                        <div key={log.id} className="px-4 py-2.5 flex items-center gap-3">
                          <span style={{ color: 'var(--muted)' }}>
                            {new Date(log.timestamp).toLocaleTimeString()}
                          </span>
                          <span style={{ color: 'var(--accent)' }}>{log.tool}</span>
                          <span className="truncate" style={{ color: 'var(--muted)' }}>
                            {log.detail} ({log.latency_ms}ms)
                          </span>
                        </div>
                      ))
                    )}
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* SETTINGS TAB */}
          {activeTab === 'settings' && activeSpace && (
            <div className="max-w-2xl space-y-5">
              <div
                className="rounded-xl border p-5 space-y-4"
                style={{ background: 'var(--card)', borderColor: 'var(--border)' }}
              >
                <h2
                  className="text-sm font-semibold border-b pb-2.5"
                  style={{ borderColor: 'var(--card-border)' }}
                >
                  Chunking & Vector Isolation
                </h2>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 text-xs">
                  <label className="space-y-1.5">
                    <span style={{ color: 'var(--muted)' }}>Collection Name</span>
                    <input
                      value={activeSpace.collection_name}
                      readOnly
                      className="w-full px-3 py-2 rounded-lg border font-mono"
                      style={{ background: 'var(--bg)', borderColor: 'var(--border)' }}
                    />
                  </label>
                  <label className="space-y-1.5">
                    <span style={{ color: 'var(--muted)' }}>Active Embedding Model</span>
                    <input
                      value={health?.embedding_model ?? activeSpace.embedding_model}
                      readOnly
                      className="w-full px-3 py-2 rounded-lg border font-mono"
                      style={{ background: 'var(--bg)', borderColor: 'var(--border)' }}
                    />
                  </label>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 text-xs pt-2">
                  <label className="space-y-1.5">
                    <div className="flex justify-between">
                      <span style={{ color: 'var(--muted)' }}>Chunk size</span>
                      <span className="font-mono">{chunkSize} tokens</span>
                    </div>
                    <input
                      type="range"
                      min={128}
                      max={1536}
                      step={64}
                      value={chunkSize}
                      onChange={(e) => setChunkSize(Number(e.target.value))}
                      className="w-full"
                    />
                  </label>
                  <label className="space-y-1.5">
                    <div className="flex justify-between">
                      <span style={{ color: 'var(--muted)' }}>Overlap</span>
                      <span className="font-mono">{chunkOverlap} tokens</span>
                    </div>
                    <input
                      type="range"
                      min={0}
                      max={256}
                      step={16}
                      value={chunkOverlap}
                      onChange={(e) => setChunkOverlap(Number(e.target.value))}
                      className="w-full"
                    />
                  </label>
                </div>

                <div className="flex items-center justify-between pt-2">
                  <button
                    onClick={handleDeleteSpace}
                    className="text-xs font-medium hover:underline"
                    style={{ color: 'var(--danger)' }}
                  >
                    Delete space
                  </button>
                  <button
                    onClick={handleSaveSettings}
                    className="px-3.5 py-1.5 rounded-lg text-xs font-medium"
                    style={{ background: 'var(--primary)', color: 'var(--primary-fg)' }}
                  >
                    Save & re-index
                  </button>
                </div>
              </div>

              <div
                className="rounded-xl border p-5 space-y-3"
                style={{ background: 'var(--card)', borderColor: 'var(--border)' }}
              >
                <h2
                  className="text-sm font-semibold border-b pb-2.5"
                  style={{ borderColor: 'var(--card-border)' }}
                >
                  Space Export & Import (.zip)
                </h2>
                <p className="text-xs leading-relaxed" style={{ color: 'var(--muted)' }}>
                  Export packages all raw documents, multi-tags, metadata, atomic memories, and Golden
                  QA cases into a portable <span className="font-mono">.zip</span> archive.
                </p>
                <div className="flex flex-wrap items-center gap-2 pt-1">
                  <button
                    onClick={handleExportZip}
                    className="px-3.5 py-1.5 rounded-lg text-xs font-medium border flex items-center gap-1.5 hover:opacity-85 transition"
                    style={{ background: 'var(--bg)', borderColor: 'var(--border)' }}
                  >
                    <Download className="w-3.5 h-3.5" /> Export {activeSpace.name}.zip
                  </button>
                  <button
                    onClick={() => importMergeZipRef.current?.click()}
                    className="px-3.5 py-1.5 rounded-lg text-xs font-medium border flex items-center gap-1.5 hover:opacity-85 transition"
                    style={{ background: 'var(--bg)', borderColor: 'var(--border)' }}
                  >
                    <Upload className="w-3.5 h-3.5" /> Import into {activeSpace.name}
                  </button>
                  <button
                    onClick={() => importNewZipRef.current?.click()}
                    className="px-3.5 py-1.5 rounded-lg text-xs font-medium border flex items-center gap-1.5 hover:opacity-85 transition"
                    style={{ background: 'var(--bg)', borderColor: 'var(--border)' }}
                  >
                    <Plus className="w-3.5 h-3.5" /> Import as new space
                  </button>
                </div>
              </div>
            </div>
          )}
        </div>
      </main>

      {/* Edit / Supersede Memory Modal */}
      {memoryModal && (
        <div className="fixed inset-0 bg-black/40 flex items-center justify-center p-4 z-50">
          <div
            className="w-full max-w-lg rounded-xl border p-5 space-y-4"
            style={{ background: 'var(--card)', borderColor: 'var(--border)' }}
          >
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold">
                {memoryModal.mode === 'supersede'
                  ? 'Supersede memory (preserves old fact in history)'
                  : 'Edit memory fact'}
              </h3>
              <button onClick={() => setMemoryModal(null)}>
                <X className="w-4 h-4" />
              </button>
            </div>
            <div className="space-y-3 text-xs">
              <textarea
                value={modalFactText}
                onChange={(e) => setModalFactText(e.target.value)}
                rows={4}
                className="w-full px-3 py-2 rounded-lg border outline-none"
                style={{ background: 'var(--bg)', borderColor: 'var(--border)' }}
              />
              <div className="grid grid-cols-2 gap-2">
                <input
                  value={modalTagsText}
                  onChange={(e) => setModalTagsText(e.target.value)}
                  placeholder="tags, comma-separated"
                  className="px-3 py-2 rounded-lg border font-mono outline-none"
                  style={{ background: 'var(--bg)', borderColor: 'var(--border)' }}
                />
                <label
                  className="flex items-center gap-2 px-3 py-2 rounded-lg border"
                  style={{ background: 'var(--bg)', borderColor: 'var(--border)', color: 'var(--muted)' }}
                >
                  <span>Importance</span>
                  <input
                    type="range"
                    min={0.1}
                    max={1.0}
                    step={0.1}
                    value={modalImportance}
                    onChange={(e) => setModalImportance(Number(e.target.value))}
                    className="flex-1"
                  />
                  <span className="font-mono" style={{ color: 'var(--fg)' }}>
                    {modalImportance.toFixed(1)}
                  </span>
                </label>
              </div>
            </div>
            <div className="flex justify-end gap-2">
              <button
                onClick={() => setMemoryModal(null)}
                className="px-3 py-1.5 rounded-lg text-xs border"
                style={{ borderColor: 'var(--border)' }}
              >
                Cancel
              </button>
              <button
                onClick={handleSubmitMemoryModal}
                className="px-3 py-1.5 rounded-lg text-xs font-medium"
                style={{ background: 'var(--primary)', color: 'var(--primary-fg)' }}
              >
                {memoryModal.mode === 'supersede' ? 'Supersede fact' : 'Save changes'}
              </button>
            </div>
          </div>
        </div>
      )}

      {/* New Space Modal */}
      {showNewSpace && (
        <div className="fixed inset-0 bg-black/40 flex items-center justify-center p-4 z-50">
          <div
            className="w-full max-w-md rounded-xl border p-5 space-y-4"
            style={{ background: 'var(--card)', borderColor: 'var(--border)' }}
          >
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold">Create new space</h3>
              <button onClick={() => setShowNewSpace(false)}>
                <X className="w-4 h-4" />
              </button>
            </div>
            <div className="space-y-3 text-xs">
              <input
                value={newSpaceName}
                onChange={(e) => setNewSpaceName(e.target.value)}
                placeholder="Space slug (e.g. memory or client-alpha)"
                className="w-full px-3 py-2 rounded-lg border font-mono outline-none"
                style={{ background: 'var(--bg)', borderColor: 'var(--border)' }}
              />
              <input
                value={newSpaceDesc}
                onChange={(e) => setNewSpaceDesc(e.target.value)}
                placeholder="Description"
                className="w-full px-3 py-2 rounded-lg border outline-none"
                style={{ background: 'var(--bg)', borderColor: 'var(--border)' }}
              />
            </div>
            <div className="flex justify-end gap-2">
              <button
                onClick={() => setShowNewSpace(false)}
                className="px-3 py-1.5 rounded-lg text-xs border"
                style={{ borderColor: 'var(--border)' }}
              >
                Cancel
              </button>
              <button
                onClick={handleCreateSpace}
                className="px-3 py-1.5 rounded-lg text-xs font-medium"
                style={{ background: 'var(--primary)', color: 'var(--primary-fg)' }}
              >
                Create space
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Add Note Modal */}
      {showAddSource && (
        <div className="fixed inset-0 bg-black/40 flex items-center justify-center p-4 z-50">
          <div
            className="w-full max-w-lg rounded-xl border p-5 space-y-4"
            style={{ background: 'var(--card)', borderColor: 'var(--border)' }}
          >
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold">Add note to {activeSpace?.name}</h3>
              <button onClick={() => setShowAddSource(false)}>
                <X className="w-4 h-4" />
              </button>
            </div>
            <div className="space-y-3 text-xs">
              <div className="grid grid-cols-2 gap-2">
                <input
                  value={noteName}
                  onChange={(e) => setNoteName(e.target.value)}
                  placeholder="filename.md"
                  className="px-3 py-2 rounded-lg border font-mono outline-none"
                  style={{ background: 'var(--bg)', borderColor: 'var(--border)' }}
                />
                <input
                  value={noteTagsInput}
                  onChange={(e) => setNoteTagsInput(e.target.value)}
                  placeholder="tags: arch, adr, powershell"
                  className="px-3 py-2 rounded-lg border font-mono outline-none"
                  style={{ background: 'var(--bg)', borderColor: 'var(--border)' }}
                />
              </div>
              <input
                value={noteSourceLink}
                onChange={(e) => setNoteSourceLink(e.target.value)}
                placeholder="Optional provenance link (e.g. conversation://...)"
                className="w-full px-3 py-2 rounded-lg border font-mono outline-none"
                style={{ background: 'var(--bg)', borderColor: 'var(--border)' }}
              />
              <textarea
                value={noteText}
                onChange={(e) => setNoteText(e.target.value)}
                rows={7}
                placeholder="Paste Markdown, docs, or meeting notes…"
                className="w-full px-3 py-2 rounded-lg border font-mono outline-none"
                style={{ background: 'var(--bg)', borderColor: 'var(--border)' }}
              />
            </div>
            <div className="flex justify-end gap-2">
              <button
                onClick={() => setShowAddSource(false)}
                className="px-3 py-1.5 rounded-lg text-xs border"
                style={{ borderColor: 'var(--border)' }}
              >
                Cancel
              </button>
              <button
                onClick={handleAddNote}
                className="px-3 py-1.5 rounded-lg text-xs font-medium"
                style={{ background: 'var(--primary)', color: 'var(--primary-fg)' }}
              >
                Index note
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Toast */}
      {toast && (
        <div
          className="fixed bottom-4 right-4 px-3.5 py-2 rounded-lg border text-xs font-medium z-50"
          style={{ background: 'var(--card)', borderColor: 'var(--border)' }}
        >
          {toast}
        </div>
      )}
    </div>
  );
}
