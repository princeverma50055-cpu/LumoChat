"use client";

import React, { useState, useEffect, useCallback } from "react";
import { lumoFetch } from "@lumo/api-client";

interface DeveloperKeyItem {
  id: string;
  name: string;
  key_prefix: string;
  rate_limit_rpm: number;
  last_used_at: string | null;
  revoked_at: string | null;
  created_at: string;
}

export const LumoDeveloperPortal: React.FC = () => {
  const [keys, setKeys] = useState<DeveloperKeyItem[]>([]);
  const [keyName, setKeyName] = useState("");
  const [rpmLimit, setRpmLimit] = useState(60);
  const [newlyCreatedSecret, setNewlyCreatedSecret] = useState<string | null>(null);

  const [playgroundEndpoint, setPlaygroundEndpoint] = useState<
    "/v1/chat/completions" | "/v1/models" | "/v1/embeddings"
  >("/v1/chat/completions");
  const [playgroundKey, setPlaygroundKey] = useState("");
  const [playgroundModel, setPlaygroundModel] = useState("lumo-7b-instruct");
  const [playgroundPrompt, setPlaygroundPrompt] = useState(
    "Write a concise Python async function using httpx."
  );
  const [playgroundResponse, setPlaygroundResponse] = useState<string | null>(null);
  const [rateLimitHeaders, setRateLimitHeaders] = useState<{
    limit?: string | null;
    remaining?: string | null;
    reset?: string | null;
  }>({});
  const [testingApi, setTestingApi] = useState(false);

  const loadKeys = useCallback(async () => {
    const res = await lumoFetch("/api/v1/developer/keys");
    if (res.ok) {
      setKeys(await res.json());
    }
  }, []);

  useEffect(() => {
    void loadKeys();
  }, [loadKeys]);

  const handleCreateKey = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!keyName.trim()) return;

    const res = await lumoFetch("/api/v1/developer/keys", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: keyName, rate_limit_rpm: rpmLimit }),
    });

    if (res.ok) {
      const data = await res.json();
      setNewlyCreatedSecret(data.raw_secret_key);
      setPlaygroundKey(data.raw_secret_key);
      setKeyName("");
      await loadKeys();
    }
  };

  const handleRevokeKey = async (keyId: string) => {
    const res = await lumoFetch(`/api/v1/developer/keys/${keyId}`, {
      method: "DELETE",
    });
    if (res.ok) {
      await loadKeys();
    }
  };

  const handleRunPlayground = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!playgroundKey.trim() || testingApi) return;

    setTestingApi(true);
    setPlaygroundResponse(null);

    try {
      const isGetModels = playgroundEndpoint === "/v1/models";
      const isEmbeddings = playgroundEndpoint === "/v1/embeddings";

      const res = await lumoFetch(playgroundEndpoint, {
        method: isGetModels ? "GET" : "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${playgroundKey.trim()}`,
        },
        body: isGetModels
          ? undefined
          : isEmbeddings
          ? JSON.stringify({
              model: "bge-large-en-v1.5",
              input: playgroundPrompt,
            })
          : JSON.stringify({
              model: playgroundModel,
              messages: [{ role: "user", content: playgroundPrompt }],
              stream: false,
            }),
      });

      setRateLimitHeaders({
        limit: res.headers.get("X-RateLimit-Limit"),
        remaining: res.headers.get("X-RateLimit-Remaining"),
        reset: res.headers.get("X-RateLimit-Reset"),
      });

      const body = await res.json();
      setPlaygroundResponse(JSON.stringify(body, null, 2));
    } catch (err: unknown) {
      setPlaygroundResponse(
        err instanceof Error ? `Error: ${err.message}` : "Request failed"
      );
    } finally {
      setTestingApi(false);
    }
  };

  return (
    <div className="min-h-screen bg-zinc-950 p-8 text-zinc-100">
      <div className="mx-auto max-w-6xl space-y-8">
        <header className="border-b border-zinc-800 pb-4">
          <h1 className="text-lg font-semibold text-white">
            LUMO Developer Portal &amp; OpenAI-Compatible Gateway
          </h1>
          <p className="text-xs text-zinc-400">
            Manage SHA-256 `lumo_sk_...` API keys, RPM rate limits, and test `/v1/models`, `/v1/chat/completions` &amp; `/v1/embeddings`
          </p>
        </header>

        <section className="rounded-xl border border-zinc-800 bg-zinc-900/40 p-6">
          <h2 className="mb-4 text-sm font-semibold text-white">Generate New Secret API Key</h2>
          <form onSubmit={handleCreateKey} className="flex flex-wrap items-center gap-3">
            <input
              type="text"
              value={keyName}
              onChange={(e) => setKeyName(e.target.value)}
              placeholder="Key Name (e.g. ProjectX Hub Production)"
              className="flex-1 rounded-xl border border-zinc-800 bg-zinc-950 px-4 py-2.5 text-xs text-white"
            />
            <div className="flex items-center gap-2 text-xs text-zinc-400">
              <span>RPM Limit:</span>
              <input
                type="number"
                min={5}
                max={6000}
                value={rpmLimit}
                onChange={(e) => setRpmLimit(Number(e.target.value))}
                className="w-24 rounded-xl border border-zinc-800 bg-zinc-950 px-3 py-2 text-xs text-white"
              />
            </div>
            <button
              type="submit"
              className="rounded-xl bg-indigo-600 px-5 py-2.5 text-xs font-semibold text-white hover:bg-indigo-500"
            >
              Generate Key
            </button>
          </form>

          {newlyCreatedSecret && (
            <div className="mt-4 rounded-xl border border-amber-800/80 bg-amber-950/30 p-4 text-xs">
              <div className="font-semibold text-amber-300">
                Copy your secret API key now — for security, it will never be shown again:
              </div>
              <div className="mt-2 flex items-center justify-between rounded-lg bg-zinc-950 p-3 font-mono text-emerald-400">
                <span>{newlyCreatedSecret}</span>
                <button
                  type="button"
                  onClick={() => void navigator.clipboard.writeText(newlyCreatedSecret)}
                  className="rounded bg-zinc-800 px-2.5 py-1 text-[11px] text-zinc-200 hover:bg-zinc-700"
                >
                  Copy
                </button>
              </div>
            </div>
          )}

          <div className="mt-6 overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-zinc-800 text-zinc-400">
                <tr>
                  <th className="py-2">Name</th>
                  <th className="py-2">Prefix</th>
                  <th className="py-2">RPM Limit</th>
                  <th className="py-2">Status</th>
                  <th className="py-2 text-right">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-zinc-800/70">
                {keys.map((k) => (
                  <tr key={k.id}>
                    <td className="py-3 font-medium text-zinc-200">{k.name}</td>
                    <td className="py-3 font-mono text-zinc-400">{k.key_prefix}...</td>
                    <td className="py-3 font-mono text-zinc-300">{k.rate_limit_rpm} RPM</td>
                    <td className="py-3">
                      {k.revoked_at ? (
                        <span className="rounded-full bg-red-950 px-2 py-0.5 text-[11px] text-red-400">
                          Revoked
                        </span>
                      ) : (
                        <span className="rounded-full bg-emerald-950 px-2 py-0.5 text-[11px] text-emerald-400">
                          Active
                        </span>
                      )}
                    </td>
                    <td className="py-3 text-right">
                      {!k.revoked_at && (
                        <button
                          type="button"
                          onClick={() => void handleRevokeKey(k.id)}
                          className="text-red-400 hover:underline"
                        >
                          Revoke
                        </button>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        <section className="grid grid-cols-12 gap-6">
          <div className="col-span-6 space-y-4 rounded-xl border border-zinc-800 bg-zinc-900/40 p-6">
            <h2 className="text-sm font-semibold text-white">
              Live `/v1/*` OpenAI-Compatible Gateway Playground
            </h2>
            <form onSubmit={handleRunPlayground} className="space-y-3">
              <select
                value={playgroundEndpoint}
                onChange={(e) => setPlaygroundEndpoint(e.target.value as "/v1/chat/completions" | "/v1/models" | "/v1/embeddings")}
                className="w-full rounded-xl border border-zinc-800 bg-zinc-950 px-3 py-2 font-mono text-xs text-white"
              >
                <option value="/v1/chat/completions">POST /v1/chat/completions</option>
                <option value="/v1/embeddings">POST /v1/embeddings</option>
                <option value="/v1/models">GET /v1/models</option>
              </select>
              <input
                type="password"
                value={playgroundKey}
                onChange={(e) => setPlaygroundKey(e.target.value)}
                placeholder="Paste Bearer Key (lumo_sk_...)"
                className="w-full rounded-xl border border-zinc-800 bg-zinc-950 px-3 py-2 font-mono text-xs text-white"
              />
              {playgroundEndpoint === "/v1/chat/completions" && (
                <select
                  value={playgroundModel}
                  onChange={(e) => setPlaygroundModel(e.target.value)}
                  className="w-full rounded-xl border border-zinc-800 bg-zinc-950 px-3 py-2 text-xs text-white"
                >
                  <option value="lumo-7b-instruct">lumo-7b-instruct</option>
                  <option value="lumo-coder-14b">lumo-coder-14b</option>
                  <option value="lumo-vision-7b">lumo-vision-7b</option>
                </select>
              )}
              {playgroundEndpoint !== "/v1/models" && (
                <textarea
                  value={playgroundPrompt}
                  onChange={(e) => setPlaygroundPrompt(e.target.value)}
                  rows={4}
                  className="w-full rounded-xl border border-zinc-800 bg-zinc-950 p-3 text-xs text-white"
                />
              )}
              <button
                type="submit"
                disabled={testingApi}
                className="w-full rounded-xl bg-emerald-600 py-2.5 text-xs font-semibold text-white hover:bg-emerald-500"
              >
                {testingApi ? "Sending Request..." : "Send OpenAI-Compatible Request"}
              </button>
            </form>
          </div>

          <div className="col-span-6 flex flex-col rounded-xl border border-zinc-800 bg-zinc-950 p-6">
            <div className="mb-3 flex items-center justify-between text-xs text-zinc-400">
              <span className="font-semibold uppercase">Gateway JSON Response</span>
              {rateLimitHeaders.limit && (
                <span className="font-mono text-[11px] text-indigo-400">
                  Remaining: {rateLimitHeaders.remaining}/{rateLimitHeaders.limit} RPM
                </span>
              )}
            </div>
            <pre className="flex-1 overflow-auto rounded-lg border border-zinc-800/80 bg-zinc-900/40 p-4 font-mono text-xs text-emerald-300">
              {playgroundResponse || "// Execute a request to inspect the OpenAI-compatible payload"}
            </pre>
          </div>
        </section>
      </div>
    </div>
  );
};
