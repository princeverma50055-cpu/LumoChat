"use client";

import React, { useState, useEffect, useCallback } from "react";
import { lumoFetch } from "@lumo/api-client";

interface SearchHit {
  index: number;
  title: string;
  url: string;
  snippet: string;
  source_engine: string;
}

interface SearchHistoryItem {
  id: string;
  query_text: string;
  created_at: string;
}

interface SandboxHistoryItem {
  id: string;
  language: string;
  source_code: string;
  exit_code: number | null;
  created_at: string;
}

interface LumoSearchCodeWorkspaceProps {
  defaultTab?: "search" | "code";
}

export const LumoSearchCodeWorkspace: React.FC<LumoSearchCodeWorkspaceProps> = ({
  defaultTab = "search",
}) => {
  const [activeTab, setActiveTab] = useState<"search" | "code">(defaultTab);

  const [query, setQuery] = useState("");
  const [searchModelSlug, setSearchModelSlug] = useState("lumo-7b-instruct");
  const [synthesizedAnswer, setSynthesizedAnswer] = useState<string | null>(null);
  const [results, setResults] = useState<SearchHit[]>([]);
  const [searchHistory, setSearchHistory] = useState<SearchHistoryItem[]>([]);
  const [searching, setSearching] = useState(false);

  const [language, setLanguage] = useState<"python" | "javascript" | "bash">("python");
  const [sourceCode, setSourceCode] = useState(
    'print("Hello from LUMO Isolated Code Sandbox!")\nfor i in range(3):\n    print(f"Count: {i}")'
  );
  const [stdinInput, setStdinInput] = useState("");
  const [timeoutSec, setTimeoutSec] = useState(5.0);
  const [stdout, setStdout] = useState<string | null>(null);
  const [stderr, setStderr] = useState<string | null>(null);
  const [exitCode, setExitCode] = useState<number | null>(null);
  const [sandboxHistory, setSandboxHistory] = useState<SandboxHistoryItem[]>([]);
  const [executing, setExecuting] = useState(false);

  const loadHistory = useCallback(async () => {
    try {
      const [sRes, cRes] = await Promise.all([
        lumoFetch("/api/v1/search/history"),
        lumoFetch("/api/v1/code/sandboxes"),
      ]);
      if (sRes.ok) setSearchHistory(await sRes.json());
      if (cRes.ok) setSandboxHistory(await cRes.json());
    } catch {
      // Handled when offline
    }
  }, []);

  useEffect(() => {
    setActiveTab(defaultTab);
  }, [defaultTab]);

  useEffect(() => {
    void loadHistory();
  }, [loadHistory]);

  const handleSearch = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!query.trim()) return;
    setSearching(true);
    try {
      const res = await lumoFetch("/api/v1/search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query,
          max_results: 5,
          synthesize_answer: true,
          model_slug: searchModelSlug,
        }),
      });
      if (res.ok) {
        const data = await res.json();
        setSynthesizedAnswer(data.synthesized_answer);
        setResults(data.results || []);
        await loadHistory();
      }
    } finally {
      setSearching(false);
    }
  };

  const handleExecuteCode = async (e: React.FormEvent) => {
    e.preventDefault();
    setExecuting(true);
    setStdout(null);
    setStderr(null);
    setExitCode(null);

    try {
      const res = await lumoFetch("/api/v1/code/execute", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          language,
          source_code: sourceCode,
          stdin: stdinInput || undefined,
          timeout_seconds: timeoutSec,
        }),
      });
      if (res.ok) {
        const data = await res.json();
        setStdout(data.stdout);
        setStderr(data.stderr);
        setExitCode(data.exit_code);
        await loadHistory();
      } else {
        const err = await res.json();
        setStderr(err.detail || "Execution validation error");
      }
    } finally {
      setExecuting(false);
    }
  };

  return (
    <div className="flex h-screen flex-col bg-zinc-950 text-zinc-100">
      <header className="flex items-center justify-between border-b border-zinc-800 px-6 py-3.5">
        <div>
          <h1 className="text-base font-semibold text-white">LUMO SEARCH &amp; CODE Workspace</h1>
          <p className="text-xs text-zinc-400">Self-Hosted Web Aggregation &amp; Isolated Sandbox</p>
        </div>
        <div className="flex gap-2">
          <button
            type="button"
            onClick={() => setActiveTab("search")}
            className={`rounded-lg px-4 py-1.5 text-xs font-medium ${
              activeTab === "search" ? "bg-indigo-600 text-white" : "bg-zinc-900 text-zinc-400"
            }`}
          >
            LUMO SEARCH ({searchHistory.length})
          </button>
          <button
            type="button"
            onClick={() => setActiveTab("code")}
            className={`rounded-lg px-4 py-1.5 text-xs font-medium ${
              activeTab === "code" ? "bg-indigo-600 text-white" : "bg-zinc-900 text-zinc-400"
            }`}
          >
            LUMO CODE Sandbox ({sandboxHistory.length})
          </button>
        </div>
      </header>

      {activeTab === "search" ? (
        <main className="flex-1 space-y-6 overflow-y-auto p-8">
          <form onSubmit={handleSearch} className="mx-auto flex max-w-3xl gap-3">
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search the web with AI citation synthesis..."
              className="flex-1 rounded-xl border border-zinc-800 bg-zinc-900 px-4 py-3 text-sm text-white focus:outline-none"
            />
            <select
              value={searchModelSlug}
              onChange={(e) => setSearchModelSlug(e.target.value)}
              className="rounded-xl border border-zinc-800 bg-zinc-900 px-3 py-3 text-xs text-white"
            >
              <option value="lumo-7b-instruct">LUMO 7B</option>
              <option value="lumo-coder-14b">LUMO Coder 14B</option>
            </select>
            <button
              type="submit"
              disabled={searching}
              className="rounded-xl bg-indigo-600 px-6 py-3 text-xs font-semibold text-white hover:bg-indigo-500"
            >
              {searching ? "Searching..." : "Search"}
            </button>
          </form>

          {synthesizedAnswer && (
            <div className="mx-auto max-w-3xl rounded-xl border border-indigo-900/60 bg-zinc-900/40 p-6">
              <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-indigo-400">
                AI Synthesized Summary &amp; Citations
              </h3>
              <p className="whitespace-pre-wrap text-sm leading-relaxed text-zinc-200">
                {synthesizedAnswer}
              </p>
            </div>
          )}

          <div className="mx-auto max-w-3xl space-y-3">
            {results.map((r) => (
              <div key={r.index} className="rounded-xl border border-zinc-800 bg-zinc-900/20 p-4">
                <div className="flex items-center justify-between text-xs text-zinc-400">
                  <a
                    href={r.url}
                    target="_blank"
                    rel="noreferrer"
                    className="font-medium text-indigo-400 hover:underline"
                  >
                    [{r.index}] {r.title}
                  </a>
                  <span className="font-mono text-[11px] text-zinc-500">{r.source_engine}</span>
                </div>
                <p className="mt-1.5 text-xs text-zinc-300">{r.snippet}</p>
              </div>
            ))}
          </div>
        </main>
      ) : (
        <main className="grid flex-1 grid-cols-12 gap-6 overflow-hidden p-8">
          <section className="col-span-7 flex flex-col space-y-3 rounded-xl border border-zinc-800 bg-zinc-900/40 p-6">
            <div className="flex items-center justify-between gap-3">
              <select
                value={language}
                onChange={(e) => setLanguage(e.target.value as "python" | "javascript" | "bash")}
                className="rounded-lg border border-zinc-800 bg-zinc-900 px-3 py-1.5 text-xs text-white"
              >
                <option value="python">Python 3 (AST Security Guarded)</option>
                <option value="javascript">Node.js JavaScript</option>
                <option value="bash">Bash Script</option>
              </select>
              <div className="flex items-center gap-2 text-xs text-zinc-400">
                <span>Timeout (s):</span>
                <input
                  type="number"
                  min={1}
                  max={15}
                  step={0.5}
                  value={timeoutSec}
                  onChange={(e) => setTimeoutSec(Number(e.target.value))}
                  className="w-16 rounded border border-zinc-800 bg-zinc-950 px-2 py-1 text-xs text-white"
                />
              </div>
              <button
                type="button"
                onClick={handleExecuteCode}
                disabled={executing}
                className="rounded-lg bg-emerald-600 px-4 py-1.5 text-xs font-semibold text-white hover:bg-emerald-500"
              >
                {executing ? "Executing..." : "Run Code"}
              </button>
            </div>
            <textarea
              value={sourceCode}
              onChange={(e) => setSourceCode(e.target.value)}
              rows={13}
              className="w-full flex-1 rounded-xl border border-zinc-800 bg-zinc-950 p-4 font-mono text-xs text-zinc-100 focus:outline-none"
            />
            <input
              type="text"
              value={stdinInput}
              onChange={(e) => setStdinInput(e.target.value)}
              placeholder="Optional STDIN input stream..."
              className="w-full rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-2 font-mono text-xs text-zinc-200"
            />
          </section>

          <section className="col-span-5 flex flex-col rounded-xl border border-zinc-800 bg-zinc-950 p-6">
            <h3 className="mb-3 text-xs font-semibold uppercase tracking-wider text-zinc-400">
              Execution Output (Exit Code: {exitCode ?? "N/A"})
            </h3>
            <div className="flex-1 space-y-4 overflow-y-auto font-mono text-xs">
              <div>
                <div className="text-zinc-500">STDOUT:</div>
                <pre className="mt-1 whitespace-pre-wrap text-emerald-400">{stdout || "No output"}</pre>
              </div>
              {stderr && (
                <div>
                  <div className="text-zinc-500">STDERR / SECURITY VIOLATION:</div>
                  <pre className="mt-1 whitespace-pre-wrap text-red-400">{stderr}</pre>
                </div>
              )}
            </div>
          </section>
        </main>
      )}
    </div>
  );
};
