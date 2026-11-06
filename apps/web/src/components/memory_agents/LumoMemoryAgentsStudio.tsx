"use client";

import React, { useState, useEffect, useCallback } from "react";
import { lumoFetch } from "@lumo/api-client";

interface MemoryItem {
  id: string;
  memory_text: string;
  importance_score: number;
  created_at: string;
}

interface RecallHit {
  id: string;
  memory_text: string;
  importance_score: number;
  cosine_similarity: number;
  hybrid_rank_score: number;
}

interface AgentItem {
  id: string;
  name: string;
  description?: string | null;
  system_instructions: string;
  model_slug: string;
  tools: { id: string; tool_name: string }[];
}

interface ReActStep {
  step_number: number;
  thought: string;
  action?: string | null;
  action_input?: string | null;
  observation?: string | null;
  final_answer?: string | null;
  latency_ms: number;
}

const AVAILABLE_TOOLS = [
  { id: "web_search", label: "LUMO Web Search" },
  { id: "python_sandbox", label: "Python Sandbox" },
  { id: "library_rag", label: "LUMO Library RAG" },
  { id: "memory_recall", label: "Semantic Memory Recall" },
  { id: "calculator", label: "AST Math Calculator" },
] as const;

interface LumoMemoryAgentsStudioProps {
  defaultTab?: "memory" | "agents";
}

export const LumoMemoryAgentsStudio: React.FC<LumoMemoryAgentsStudioProps> = ({
  defaultTab = "agents",
}) => {
  const [activeTab, setActiveTab] = useState<"memory" | "agents">(defaultTab);

  const [memories, setMemories] = useState<MemoryItem[]>([]);
  const [newMemoryText, setNewMemoryText] = useState("");
  const [importance, setImportance] = useState(0.75);
  const [editingMemoryId, setEditingMemoryId] = useState<string | null>(null);
  const [editingMemoryText, setEditingMemoryText] = useState("");
  const [autoExtractInput, setAutoExtractInput] = useState("");
  const [recallQuery, setRecallQuery] = useState("");
  const [recallHits, setRecallHits] = useState<RecallHit[]>([]);

  const [agents, setAgents] = useState<AgentItem[]>([]);
  const [selectedAgentId, setSelectedAgentId] = useState<string | null>(null);
  const [agentName, setAgentName] = useState("");
  const [agentDescription, setAgentDescription] = useState("");
  const [agentModelSlug, setAgentModelSlug] = useState("lumo-7b-instruct");
  const [agentInstructions, setAgentInstructions] = useState(
    "You are an autonomous LUMO research and engineering agent. Use tools methodically to verify facts and compute accurate solutions."
  );
  const [selectedTools, setSelectedTools] = useState<string[]>([
    "web_search",
    "python_sandbox",
    "calculator",
  ]);
  const [runGoal, setRunGoal] = useState("");
  const [runSteps, setRunSteps] = useState<ReActStep[]>([]);
  const [finalOutput, setFinalOutput] = useState<string | null>(null);
  const [runningAgent, setRunningAgent] = useState(false);

  const loadMemories = useCallback(async () => {
    const res = await lumoFetch("/api/v1/memory");
    if (res.ok) setMemories(await res.json());
  }, []);

  const loadAgents = useCallback(async () => {
    const res = await lumoFetch("/api/v1/agents");
    if (res.ok) {
      const data: AgentItem[] = await res.json();
      setAgents(data);
      if (data.length > 0 && !selectedAgentId) {
        if (data[0]) setSelectedAgentId(data[0].id);
      }
    }
  }, [selectedAgentId]);

  useEffect(() => {
    setActiveTab(defaultTab);
  }, [defaultTab]);

  useEffect(() => {
    void loadMemories();
    void loadAgents();
  }, [loadMemories, loadAgents]);

  const handleAddMemory = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newMemoryText.trim()) return;
    const res = await lumoFetch("/api/v1/memory", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ memory_text: newMemoryText, importance_score: importance }),
    });
    if (res.ok) {
      setNewMemoryText("");
      await loadMemories();
    }
  };

  const handleUpdateMemory = async (memoryId: string) => {
    if (!editingMemoryText.trim()) return;
    const res = await lumoFetch(`/api/v1/memory/${memoryId}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ memory_text: editingMemoryText }),
    });
    if (res.ok) {
      setEditingMemoryId(null);
      await loadMemories();
    }
  };

  const handleDeleteMemory = async (memoryId: string) => {
    const res = await lumoFetch(`/api/v1/memory/${memoryId}`, {
      method: "DELETE",
    });
    if (res.ok) {
      await loadMemories();
    }
  };

  const handleAutoExtract = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!autoExtractInput.trim()) return;
    const res = await lumoFetch("/api/v1/memory/auto-extract", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ user_message: autoExtractInput }),
    });
    if (res.ok) {
      setAutoExtractInput("");
      await loadMemories();
    }
  };

  const handleRecallSearch = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!recallQuery.trim()) return;
    const res = await lumoFetch("/api/v1/memory/recall", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query: recallQuery, top_k: 5 }),
    });
    if (res.ok) {
      const data = await res.json();
      setRecallHits(data.hits || []);
    }
  };

  const handleCreateAgent = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!agentName.trim()) return;
    const res = await lumoFetch("/api/v1/agents", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        name: agentName,
        description: agentDescription.trim() || undefined,
        system_instructions: agentInstructions,
        model_slug: agentModelSlug,
        tools: selectedTools.map((t) => ({ tool_name: t, tool_config_json: {} })),
      }),
    });
    if (res.ok) {
      const created: AgentItem = await res.json();
      setAgents((prev) => [created, ...prev]);
      setSelectedAgentId(created.id);
      setAgentName("");
      setAgentDescription("");
    }
  };

  const handleExecuteAgent = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedAgentId || !runGoal.trim() || runningAgent) return;
    setRunningAgent(true);
    setRunSteps([]);
    setFinalOutput(null);

    try {
      const res = await lumoFetch(`/api/v1/agents/${selectedAgentId}/runs`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ goal: runGoal, max_iterations: 4 }),
      });
      if (res.ok) {
        const data = await res.json();
        setRunSteps(data.steps_json || []);
        setFinalOutput(data.final_output);
      }
    } finally {
      setRunningAgent(false);
    }
  };

  const toggleTool = (toolId: string) => {
    setSelectedTools((prev) =>
      prev.includes(toolId) ? prev.filter((id) => id !== toolId) : [...prev, toolId]
    );
  };

  return (
    <div className="flex min-h-screen flex-col bg-zinc-950 text-zinc-100">
      <header className="flex items-center justify-between border-b border-zinc-800 px-6 py-4">
        <div>
          <h1 className="text-base font-semibold text-white">LUMO MEMORY &amp; AGENTS Studio</h1>
          <p className="text-xs text-zinc-400">
            1536-d pgvector Hybrid Memory &amp; Autonomous ReAct Tool-Calling Agents
          </p>
        </div>
        <div className="flex gap-2">
          <button
            type="button"
            onClick={() => setActiveTab("agents")}
            className={`rounded-lg px-4 py-1.5 text-xs font-medium ${
              activeTab === "agents" ? "bg-indigo-600 text-white" : "bg-zinc-900 text-zinc-400"
            }`}
          >
            Autonomous Agents ({agents.length})
          </button>
          <button
            type="button"
            onClick={() => setActiveTab("memory")}
            className={`rounded-lg px-4 py-1.5 text-xs font-medium ${
              activeTab === "memory" ? "bg-indigo-600 text-white" : "bg-zinc-900 text-zinc-400"
            }`}
          >
            Semantic Memory ({memories.length})
          </button>
        </div>
      </header>

      {activeTab === "agents" ? (
        <main className="mx-auto grid w-full max-w-6xl flex-1 grid-cols-12 gap-6 p-8">
          <section className="col-span-5 space-y-5 rounded-xl border border-zinc-800 bg-zinc-900/40 p-6">
            <h2 className="text-sm font-semibold text-white">Create Custom ReAct Agent</h2>
            <form onSubmit={handleCreateAgent} className="space-y-3">
              <input
                type="text"
                value={agentName}
                onChange={(e) => setAgentName(e.target.value)}
                placeholder="Agent Name (e.g. Quant Research Agent)"
                className="w-full rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-2 text-xs text-white"
              />
              <input
                type="text"
                value={agentDescription}
                onChange={(e) => setAgentDescription(e.target.value)}
                placeholder="Description (Optional)"
                className="w-full rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-2 text-xs text-white"
              />
              <select
                value={agentModelSlug}
                onChange={(e) => setAgentModelSlug(e.target.value)}
                className="w-full rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-2 text-xs text-white"
              >
                <option value="lumo-7b-instruct">lumo-7b-instruct</option>
                <option value="lumo-coder-14b">lumo-coder-14b</option>
              </select>
              <textarea
                value={agentInstructions}
                onChange={(e) => setAgentInstructions(e.target.value)}
                rows={3}
                className="w-full rounded-lg border border-zinc-800 bg-zinc-950 p-3 text-xs text-white"
              />
              <div className="space-y-1.5">
                <div className="text-xs font-medium text-zinc-400">Enabled Agent Tools:</div>
                <div className="flex flex-wrap gap-2">
                  {AVAILABLE_TOOLS.map((tool) => (
                    <button
                      key={tool.id}
                      type="button"
                      onClick={() => toggleTool(tool.id)}
                      className={`rounded-md border px-2.5 py-1 text-[11px] ${
                        selectedTools.includes(tool.id)
                          ? "border-indigo-500 bg-indigo-600/20 text-indigo-300"
                          : "border-zinc-800 bg-zinc-900 text-zinc-500"
                      }`}
                    >
                      {tool.label}
                    </button>
                  ))}
                </div>
              </div>
              <button
                type="submit"
                className="w-full rounded-xl bg-indigo-600 py-2 text-xs font-semibold text-white hover:bg-indigo-500"
              >
                Save Agent
              </button>
            </form>

            <div className="border-t border-zinc-800 pt-4">
              <div className="mb-2 text-xs font-semibold uppercase text-zinc-400">Your Agents</div>
              <ul className="space-y-1.5">
                {agents.map((ag) => (
                  <li key={ag.id}>
                    <button
                      type="button"
                      onClick={() => setSelectedAgentId(ag.id)}
                      className={`w-full rounded-lg px-3 py-2 text-left text-xs ${
                        selectedAgentId === ag.id
                          ? "bg-indigo-600/20 font-semibold text-indigo-300"
                          : "bg-zinc-900/60 text-zinc-300"
                      }`}
                    >
                      <div>{ag.name}</div>
                      <div className="mt-0.5 text-[10px] text-zinc-500">
                        Tools: {ag.tools.map((t) => t.tool_name).join(", ") || "all"}
                      </div>
                    </button>
                  </li>
                ))}
              </ul>
            </div>
          </section>

          <section className="col-span-7 flex flex-col space-y-5 rounded-xl border border-zinc-800 bg-zinc-900/20 p-6">
            <h2 className="text-sm font-semibold text-white">Autonomous ReAct Execution Trace</h2>
            <form onSubmit={handleExecuteAgent} className="flex gap-3">
              <input
                type="text"
                value={runGoal}
                onChange={(e) => setRunGoal(e.target.value)}
                placeholder="Assign a multi-step goal to the selected agent..."
                className="flex-1 rounded-xl border border-zinc-800 bg-zinc-950 px-4 py-2.5 text-sm text-white"
              />
              <button
                type="submit"
                disabled={!selectedAgentId || runningAgent}
                className="rounded-xl bg-emerald-600 px-5 py-2.5 text-xs font-semibold text-white hover:bg-emerald-500 disabled:opacity-40"
              >
                {runningAgent ? "Running..." : "Run Agent"}
              </button>
            </form>

            <div className="flex-1 space-y-3 overflow-y-auto">
              {runSteps.map((step) => (
                <div
                  key={step.step_number}
                  className="rounded-xl border border-zinc-800 bg-zinc-950 p-4 text-xs"
                >
                  <div className="mb-1 flex items-center justify-between text-zinc-400">
                    <span className="font-semibold text-indigo-400">Step #{step.step_number}</span>
                    <span className="font-mono text-[11px]">{step.latency_ms} ms</span>
                  </div>
                  <p className="text-zinc-200">
                    <strong className="text-zinc-400">Thought:</strong> {step.thought}
                  </p>
                  {step.action && (
                    <div className="mt-2 rounded border border-zinc-800 bg-zinc-900/60 p-2 font-mono text-[11px] text-amber-300">
                      Action: {step.action}({step.action_input})
                    </div>
                  )}
                  {step.observation && (
                    <div className="mt-2 rounded border border-zinc-800/80 bg-zinc-900/30 p-2 font-mono text-[11px] text-emerald-300">
                      Observation: {step.observation}
                    </div>
                  )}
                </div>
              ))}

              {finalOutput && (
                <div className="rounded-xl border border-emerald-900/70 bg-emerald-950/20 p-4">
                  <div className="mb-1 text-xs font-semibold uppercase text-emerald-400">
                    Final Agent Output
                  </div>
                  <p className="whitespace-pre-wrap text-sm text-zinc-100">{finalOutput}</p>
                </div>
              )}
            </div>
          </section>
        </main>
      ) : (
        <main className="mx-auto grid w-full max-w-6xl flex-1 grid-cols-12 gap-6 p-8">
          <section className="col-span-6 space-y-5 rounded-xl border border-zinc-800 bg-zinc-900/40 p-6">
            <h2 className="text-sm font-semibold text-white">Store Long-Term Semantic Memory</h2>
            <form onSubmit={handleAddMemory} className="space-y-3">
              <textarea
                value={newMemoryText}
                onChange={(e) => setNewMemoryText(e.target.value)}
                rows={3}
                placeholder="e.g. I build full-stack applications with Next.js, FastAPI, PostgreSQL pgvector, and Docker."
                className="w-full rounded-xl border border-zinc-800 bg-zinc-950 p-3 text-xs text-white"
              />
              <div className="flex items-center justify-between text-xs">
                <label className="text-zinc-400">
                  Importance Score: <span className="font-mono text-white">{importance}</span>
                </label>
                <input
                  type="range"
                  min={0.1}
                  max={1.0}
                  step={0.05}
                  value={importance}
                  onChange={(e) => setImportance(parseFloat(e.target.value))}
                />
                <button
                  type="submit"
                  className="rounded-xl bg-indigo-600 px-4 py-2 font-semibold text-white"
                >
                  Save Memory
                </button>
              </div>
            </form>

            <form onSubmit={handleAutoExtract} className="flex gap-2 border-t border-zinc-800 pt-4">
              <input
                type="text"
                value={autoExtractInput}
                onChange={(e) => setAutoExtractInput(e.target.value)}
                placeholder="Auto-extract facts from message (e.g. 'My stack is FastAPI...')"
                className="flex-1 rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-1.5 text-xs text-white"
              />
              <button
                type="submit"
                className="rounded-lg bg-zinc-800 px-3 py-1.5 text-xs text-zinc-200 hover:bg-zinc-700"
              >
                Auto-Extract
              </button>
            </form>

            <div className="space-y-2 pt-3">
              {memories.map((m) => (
                <div
                  key={m.id}
                  className="rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-2 text-xs"
                >
                  {editingMemoryId === m.id ? (
                    <div className="flex gap-2">
                      <input
                        type="text"
                        value={editingMemoryText}
                        onChange={(e) => setEditingMemoryText(e.target.value)}
                        className="flex-1 rounded border border-zinc-700 bg-zinc-900 px-2 py-1 text-xs text-white"
                      />
                      <button
                        type="button"
                        onClick={() => void handleUpdateMemory(m.id)}
                        className="text-emerald-400 hover:underline"
                      >
                        Save
                      </button>
                      <button
                        type="button"
                        onClick={() => setEditingMemoryId(null)}
                        className="text-zinc-400 hover:underline"
                      >
                        Cancel
                      </button>
                    </div>
                  ) : (
                    <div className="flex items-center justify-between">
                      <span className="text-zinc-200">{m.memory_text}</span>
                      <div className="ml-3 flex items-center gap-2">
                        <span className="font-mono text-[11px] text-indigo-400">
                          imp={m.importance_score.toFixed(2)}
                        </span>
                        <button
                          type="button"
                          onClick={() => {
                            setEditingMemoryId(m.id);
                            setEditingMemoryText(m.memory_text);
                          }}
                          className="text-zinc-400 hover:text-white"
                        >
                          Edit
                        </button>
                        <button
                          type="button"
                          onClick={() => void handleDeleteMemory(m.id)}
                          className="text-red-400 hover:underline"
                        >
                          Delete
                        </button>
                      </div>
                    </div>
                  )}
                </div>
              ))}
            </div>
          </section>

          <section className="col-span-6 space-y-4 rounded-xl border border-zinc-800 bg-zinc-900/20 p-6">
            <h2 className="text-sm font-semibold text-white">
              Hybrid Vector Recall (0.75 Cosine + 0.25 Importance)
            </h2>
            <form onSubmit={handleRecallSearch} className="flex gap-2">
              <input
                type="text"
                value={recallQuery}
                onChange={(e) => setRecallQuery(e.target.value)}
                placeholder="Query long-term memory..."
                className="flex-1 rounded-xl border border-zinc-800 bg-zinc-950 px-3 py-2 text-xs text-white"
              />
              <button
                type="submit"
                className="rounded-xl bg-indigo-600 px-4 py-2 text-xs font-semibold text-white"
              >
                Recall
              </button>
            </form>

            <div className="space-y-2.5">
              {recallHits.map((hit) => (
                <div key={hit.id} className="rounded-lg border border-zinc-800 bg-zinc-950 p-3 text-xs">
                  <div className="mb-1 flex justify-between font-mono text-[11px] text-emerald-400">
                    <span>Hybrid Score: {(hit.hybrid_rank_score * 100).toFixed(1)}%</span>
                    <span>Cosine: {(hit.cosine_similarity * 100).toFixed(1)}%</span>
                  </div>
                  <p className="text-zinc-200">{hit.memory_text}</p>
                </div>
              ))}
            </div>
          </section>
        </main>
      )}
    </div>
  );
};
