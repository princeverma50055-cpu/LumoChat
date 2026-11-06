"use client";

import React, { useState, useEffect, useCallback } from "react";
import { lumoFetch } from "@lumo/api-client";

export interface LibraryItem {
  id: string;
  name: string;
  description?: string | null;
  created_at: string;
}

export interface DocumentItem {
  id: string;
  library_id: string;
  title: string;
  mime_type: string;
  size_bytes: number;
  status: "processing" | "indexed" | "failed";
  created_at: string;
}

export interface ChunkItem {
  id: string;
  document_id: string;
  chunk_index: number;
  content: string;
  token_count: number;
}

export interface SearchHit {
  chunk_id: string;
  document_id: string;
  document_title: string;
  chunk_index: number;
  content: string;
  token_count: number;
  relevance_score: number;
}

export const LumoLibraryManager: React.FC = () => {
  const [libraries, setLibraries] = useState<LibraryItem[]>([]);
  const [activeLibraryId, setActiveLibraryId] = useState<string | null>(null);
  const [documents, setDocuments] = useState<DocumentItem[]>([]);
  const [newLibName, setNewLibName] = useState("");
  const [newLibDesc, setNewLibDesc] = useState("");
  const [uploading, setUploading] = useState(false);
  const [uploadStatus, setUploadStatus] = useState<string | null>(null);
  const [selectedDocChunks, setSelectedDocChunks] = useState<ChunkItem[]>([]);

  const [searchQuery, setSearchQuery] = useState("");
  const [searchHits, setSearchHits] = useState<SearchHit[]>([]);
  const [searching, setSearching] = useState(false);

  const fetchLibraries = useCallback(async () => {
    const res = await lumoFetch("/api/v1/library/libraries");
    if (res.ok) {
      const data: LibraryItem[] = await res.json();
      setLibraries(data);
      if (data.length > 0 && !activeLibraryId) {
        if (data[0]) setActiveLibraryId(data[0].id);
      }
    }
  }, [activeLibraryId]);

  const fetchDocuments = useCallback(async (libId: string) => {
    const res = await lumoFetch(`/api/v1/library/libraries/${libId}/documents`);
    if (res.ok) {
      setDocuments(await res.json());
    }
  }, []);

  useEffect(() => {
    void fetchLibraries();
  }, [fetchLibraries]);

  useEffect(() => {
    if (activeLibraryId) {
      void fetchDocuments(activeLibraryId);
    }
  }, [activeLibraryId, fetchDocuments]);

  const handleCreateLibrary = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newLibName.trim()) return;
    const res = await lumoFetch("/api/v1/library/libraries", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        name: newLibName,
        description: newLibDesc.trim() || undefined,
      }),
    });
    if (res.ok) {
      const created: LibraryItem = await res.json();
      setLibraries((prev) => [created, ...prev]);
      setActiveLibraryId(created.id);
      setNewLibName("");
      setNewLibDesc("");
    }
  };

  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file || !activeLibraryId) return;

    setUploading(true);
    setUploadStatus(null);
    const formData = new FormData();
    formData.append("file", file);

    try {
      const res = await lumoFetch(`/api/v1/library/libraries/${activeLibraryId}/documents`, {
        method: "POST",
        body: formData,
      });
      if (res.ok) {
        const result = await res.json();
        setUploadStatus(
          result.deduplicated
            ? `Deduplicated '${result.document.title}' (${result.chunks_created} chunks cached)`
            : `Indexed '${result.document.title}' into ${result.chunks_created} vector chunks`
        );
        await fetchDocuments(activeLibraryId);
      }
    } finally {
      setUploading(false);
    }
  };

  const handleInspectChunks = async (documentId: string) => {
    const res = await lumoFetch(`/api/v1/library/documents/${documentId}/chunks`);
    if (res.ok) {
      setSelectedDocChunks(await res.json());
    }
  };

  const handleDeleteDocument = async (documentId: string) => {
    const res = await lumoFetch(`/api/v1/library/documents/${documentId}`, {
      method: "DELETE",
    });
    if (res.ok && activeLibraryId) {
      setSelectedDocChunks([]);
      await fetchDocuments(activeLibraryId);
    }
  };

  const handleSemanticSearch = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!searchQuery.trim()) return;
    setSearching(true);
    try {
      const res = await lumoFetch("/api/v1/library/search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query: searchQuery,
          library_ids: activeLibraryId ? [activeLibraryId] : undefined,
          top_k: 5,
        }),
      });
      if (res.ok) {
        const payload = await res.json();
        setSearchHits(payload.hits || []);
      }
    } finally {
      setSearching(false);
    }
  };

  return (
    <div className="grid min-h-screen grid-cols-12 bg-zinc-950 text-zinc-100">
      <aside className="col-span-3 border-r border-zinc-800 p-5">
        <h2 className="mb-4 text-sm font-semibold uppercase tracking-wider text-zinc-400">
          LUMO Libraries
        </h2>
        <form onSubmit={handleCreateLibrary} className="mb-4 space-y-2">
          <input
            type="text"
            value={newLibName}
            onChange={(e) => setNewLibName(e.target.value)}
            placeholder="New Library Name..."
            className="w-full rounded-lg border border-zinc-800 bg-zinc-900 px-3 py-1.5 text-xs text-white"
          />
          <input
            type="text"
            value={newLibDesc}
            onChange={(e) => setNewLibDesc(e.target.value)}
            placeholder="Description (Optional)..."
            className="w-full rounded-lg border border-zinc-800 bg-zinc-900 px-3 py-1.5 text-xs text-white"
          />
          <button
            type="submit"
            className="w-full rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-indigo-500"
          >
            Create Library
          </button>
        </form>
        <ul className="space-y-1.5">
          {libraries.map((lib) => (
            <li key={lib.id}>
              <button
                type="button"
                onClick={() => setActiveLibraryId(lib.id)}
                className={`w-full rounded-lg px-3 py-2 text-left text-sm ${
                  activeLibraryId === lib.id
                    ? "bg-indigo-600/20 font-medium text-indigo-300"
                    : "text-zinc-400 hover:bg-zinc-900"
                }`}
              >
                <div>{lib.name}</div>
                {lib.description && (
                  <div className="truncate text-[11px] text-zinc-500">{lib.description}</div>
                )}
              </button>
            </li>
          ))}
        </ul>
      </aside>

      <main className="col-span-9 space-y-8 p-8">
        <section className="rounded-xl border border-zinc-800 bg-zinc-900/40 p-6">
          <div className="flex items-center justify-between">
            <div>
              <h3 className="text-base font-semibold text-white">Document Ingestion &amp; Indexing</h3>
              <p className="text-xs text-zinc-400">
                Supported: PDF, DOCX, Markdown, CSV, JSON, Python, TypeScript (1536-d pgvector HNSW)
              </p>
            </div>
            <label className="cursor-pointer rounded-xl bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-500">
              {uploading ? "Indexing..." : "Upload File"}
              <input type="file" onChange={handleFileUpload} className="hidden" disabled={uploading} />
            </label>
          </div>

          {uploadStatus && (
            <div className="mt-3 rounded-lg border border-emerald-900 bg-emerald-950/40 px-3 py-2 text-xs text-emerald-300">
              {uploadStatus}
            </div>
          )}

          <div className="mt-5 divide-y divide-zinc-800">
            {documents.map((doc) => (
              <div key={doc.id} className="flex items-center justify-between py-2.5 text-sm">
                <div>
                  <span className="font-medium text-zinc-200">{doc.title}</span>
                  <span className="ml-3 text-xs text-zinc-500">
                    {(doc.size_bytes / 1024).toFixed(1)} KB
                  </span>
                </div>
                <div className="flex items-center gap-3">
                  <button
                    type="button"
                    onClick={() => void handleInspectChunks(doc.id)}
                    className="text-xs text-indigo-400 hover:underline"
                  >
                    View Chunks
                  </button>
                  <button
                    type="button"
                    onClick={() => void handleDeleteDocument(doc.id)}
                    className="text-xs text-red-400 hover:underline"
                  >
                    Delete
                  </button>
                  <span className="rounded-full bg-emerald-950 px-2.5 py-0.5 text-[11px] font-medium text-emerald-400">
                    {doc.status}
                  </span>
                </div>
              </div>
            ))}
          </div>

          {selectedDocChunks.length > 0 && (
            <div className="mt-4 space-y-2 rounded-lg border border-zinc-800 bg-zinc-950 p-4">
              <div className="text-xs font-semibold text-indigo-400">
                Indexed Semantic Chunks ({selectedDocChunks.length})
              </div>
              {selectedDocChunks.map((ch) => (
                <div key={ch.id} className="border-t border-zinc-800 pt-2 text-xs text-zinc-300">
                  <span className="font-mono text-[11px] text-zinc-500">
                    Chunk #{ch.chunk_index} ({ch.token_count} tok):
                  </span>{" "}
                  {ch.content}
                </div>
              ))}
            </div>
          )}
        </section>

        <section className="rounded-xl border border-zinc-800 bg-zinc-900/40 p-6">
          <h3 className="mb-3 text-base font-semibold text-white">
            Semantic Vector Retrieval (HNSW Cosine Similarity)
          </h3>
          <form onSubmit={handleSemanticSearch} className="flex gap-3">
            <input
              type="text"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Ask a question across your indexed documents..."
              className="flex-1 rounded-xl border border-zinc-800 bg-zinc-950 px-4 py-2.5 text-sm text-white"
            />
            <button
              type="submit"
              disabled={searching}
              className="rounded-xl bg-indigo-600 px-5 py-2.5 text-xs font-semibold text-white hover:bg-indigo-500"
            >
              {searching ? "Searching..." : "Search Vectors"}
            </button>
          </form>

          <div className="mt-5 space-y-3">
            {searchHits.map((hit, index) => (
              <div
                key={hit.chunk_id}
                className="rounded-lg border border-zinc-800 bg-zinc-950/70 p-4"
              >
                <div className="mb-1.5 flex items-center justify-between text-xs text-zinc-400">
                  <span className="font-semibold text-indigo-400">
                    [{index + 1}] {hit.document_title} (Chunk #{hit.chunk_index})
                  </span>
                  <span className="font-mono text-[11px] text-emerald-400">
                    Cosine Similarity: {(hit.relevance_score * 100).toFixed(1)}%
                  </span>
                </div>
                <p className="text-xs leading-relaxed text-zinc-300">{hit.content}</p>
              </div>
            ))}
          </div>
        </section>
      </main>
    </div>
  );
};
