"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import { Markdown } from "./Markdown";

interface RubricConfig {
  must_contain: string[];
  must_not_contain: string[];
  regex_pattern?: string | null;
  require_json: boolean;
  require_code_block: boolean;
  min_words: number;
  max_words: number;
}

interface BenchmarkCaseItem {
  id: string;
  suite: string;
  title: string;
  prompt: string;
  rubric: RubricConfig;
}

interface LeaderboardRow {
  rank: number;
  slug: string;
  display_name: string;
  tier: string;
  rating: number;
  last_delta: number;
  matches: number;
  wins: number;
  losses: number;
  ties: number;
  win_rate_pct: number;
  avg_ttft_ms: number | null;
  avg_tps: number | null;
  avg_rubric_score: number | null;
}

interface ContenderEval {
  overall_score: number;
  word_count: number;
  checks_passed: number;
  checks_total: number;
  checks: Array<{ rule: string; passed: boolean; detail: string }>;
}

interface ContenderSlotState {
  slot: number;
  alias: string;
  modelSlug: string;
  displayName: string;
  text: string;
  status: "idle" | "streaming" | "done" | "error";
  ttftMs: number | null;
  totalLatencyMs: number | null;
  tps: number | null;
  evaluation: ContenderEval | null;
  error?: string;
}

export interface EvalArenaPanelProps {
  onClose?: () => void;
  onToast?: (msg: string) => void;
}

const ALL_MODELS = [
  { slug: "lumo-lite", name: "LUMO Lite" },
  { slug: "lumo-pro", name: "LUMO Pro" },
  { slug: "lumo-pro-ultra", name: "LUMO Pro Ultra" },
  { slug: "lumo-max", name: "LUMO Max" },
];

export const EvalArenaPanel: React.FC<EvalArenaPanelProps> = ({ onClose, onToast }) => {
  const [activeTab, setActiveTab] = useState<"battle" | "rubric" | "leaderboard">("battle");
  const [leaderboard, setLeaderboard] = useState<LeaderboardRow[]>([]);
  const [cases, setCases] = useState<BenchmarkCaseItem[]>([]);

  // Live Battle state
  const [modelA, setModelA] = useState("lumo-lite");
  const [modelB, setModelB] = useState("lumo-pro-ultra");
  const [blindMode, setBlindMode] = useState(true);
  const [revealed, setRevealed] = useState(false);
  const [prompt, setPrompt] = useState(
    "25% of 480 + (256 * 16) kitna hota hai? Step-by-step Hinglish mein samjhao."
  );
  const [activeRubric, setActiveRubric] = useState<RubricConfig>({
    must_contain: ["120", "4096", "4216"],
    must_not_contain: [],
    require_json: false,
    require_code_block: false,
    min_words: 15,
    max_words: 0,
  });
  const [contenders, setContenders] = useState<ContenderSlotState[]>([]);
  const [isBattling, setIsBattling] = useState(false);
  const [votedThisRound, setVotedThisRound] = useState(false);

  // Offline Rubric Evaluator state
  const [candAText, setCandAText] = useState(
    "Step 1: 25% of 480 = 120.\nStep 2: 256 * 16 = 4096.\nTotal = 120 + 4096 = 4216."
  );
  const [candBText, setCandBText] = useState("Answer is around 4100.");
  const [mustContainInput, setMustContainInput] = useState("120, 4096, 4216");
  const [requireJson, setRequireJson] = useState(false);
  const [requireCode, setRequireCode] = useState(false);
  const [offlineResults, setOfflineResults] = useState<{
    winner: string | null;
    results: Array<{ label: string; evaluation: ContenderEval }>;
  } | null>(null);

  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const loadStatus = useCallback(async () => {
    try {
      const res = await fetch("/api/lumo/eval-arena");
      const data = await res.json().catch(() => null);
      if (res.ok && data) {
        if (Array.isArray(data.leaderboard)) setLeaderboard(data.leaderboard);
        if (Array.isArray(data.benchmark_cases)) setCases(data.benchmark_cases);
      }
    } catch {}
  }, []);

  useEffect(() => {
    loadStatus();
  }, [loadStatus]);

  const stopBattle = () => {
    abortRef.current?.abort();
    abortRef.current = null;
    setIsBattling(false);
  };

  const launchBattle = async () => {
    if (prompt.trim().length < 3 || isBattling) return;
    if (modelA === modelB) {
      setErrorMsg("Choose two different LUMO models for a head-to-head battle.");
      return;
    }

    setIsBattling(true);
    setErrorMsg(null);
    setRevealed(!blindMode);
    setVotedThisRound(false);
    setContenders([
      {
        slot: 0,
        alias: "Contender A",
        modelSlug: modelA,
        displayName: blindMode ? "🙈 Contender A" : modelA,
        text: "",
        status: "streaming",
        ttftMs: null,
        totalLatencyMs: null,
        tps: null,
        evaluation: null,
      },
      {
        slot: 1,
        alias: "Contender B",
        modelSlug: modelB,
        displayName: blindMode ? "🙈 Contender B" : modelB,
        text: "",
        status: "streaming",
        ttftMs: null,
        totalLatencyMs: null,
        tps: null,
        evaluation: null,
      },
    ]);

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      const res = await fetch("/api/lumo/eval-arena", {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
        body: JSON.stringify({
          action: "battle",
          prompt: prompt.trim(),
          models: [modelA, modelB],
          blind_mode: blindMode,
          rubric: activeRubric,
        }),
        signal: controller.signal,
      });

      if (!res.ok || !res.body) {
        const errData = await res.json().catch(() => ({}));
        setErrorMsg(errData?.detail || "Arena battle failed (HTTP " + res.status + ").");
        setIsBattling(false);
        return;
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let currentEvent = "message";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split(/\r?\n/);
        buffer = lines.pop() ?? "";

        for (const line of lines) {
          if (line.startsWith("event:")) {
            currentEvent = line.slice(6).trim();
            continue;
          }
          if (!line.startsWith("data:")) continue;
          const payloadStr = line.slice(5).trim();
          if (!payloadStr || payloadStr === "[DONE]") continue;

          try {
            const payload = JSON.parse(payloadStr);
            if (currentEvent === "contender_token") {
              setContenders((prev) =>
                prev.map((c) =>
                  c.slot === payload.slot
                    ? {
                        ...c,
                        text: c.text + String(payload.delta || ""),
                        ttftMs: c.ttftMs ?? payload.ttft_ms ?? null,
                      }
                    : c
                )
              );
            } else if (currentEvent === "contender_done") {
              setContenders((prev) =>
                prev.map((c) =>
                  c.slot === payload.slot
                    ? {
                        ...c,
                        status: "done",
                        ttftMs: payload.ttft_ms ?? c.ttftMs,
                        totalLatencyMs: payload.total_latency_ms ?? null,
                        tps: payload.tps ?? null,
                        evaluation: payload.evaluation ?? null,
                      }
                    : c
                )
              );
            } else if (currentEvent === "contender_error") {
              setContenders((prev) =>
                prev.map((c) =>
                  c.slot === payload.slot
                    ? { ...c, status: "error", error: String(payload.error || "Failed") }
                    : c
                )
              );
            } else if (currentEvent === "error") {
              setErrorMsg(payload.error || payload.code || "Arena error.");
            } else if (currentEvent === "done" && Array.isArray(payload.leaderboard)) {
              setLeaderboard(payload.leaderboard);
            }
          } catch {}
        }
      }
    } catch (err) {
      if ((err as Error)?.name !== "AbortError") {
        setErrorMsg((err as Error)?.message || "Connection interrupted.");
      }
    } finally {
      setIsBattling(false);
      abortRef.current = null;
    }
  };

  const castVote = async (outcome: "a_wins" | "b_wins" | "tie") => {
    setErrorMsg(null);
    const res = await fetch("/api/lumo/eval-arena", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        action: "vote",
        model_a: modelA,
        model_b: modelB,
        outcome,
        prompt_preview: prompt.slice(0, 90),
        blind_mode: blindMode,
      }),
    });
    const data = await res.json().catch(() => ({}));
    if (res.ok) {
      setRevealed(true);
      setVotedThisRound(true);
      if (Array.isArray(data.leaderboard)) setLeaderboard(data.leaderboard);
      if (onToast) onToast("ELO ratings updated! Models revealed.");
    } else {
      setErrorMsg(data?.detail || "Vote failed.");
    }
  };

  const runOfflineRubricScore = async () => {
    setErrorMsg(null);
    const keywords = mustContainInput
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
    const res = await fetch("/api/lumo/eval-arena", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        action: "score",
        candidates: [
          { label: "Candidate A (" + modelA + ")", model_slug: modelA, content: candAText },
          { label: "Candidate B (" + modelB + ")", model_slug: modelB, content: candBText },
        ],
        rubric: {
          must_contain: keywords,
          require_json: requireJson,
          require_code_block: requireCode,
          min_words: 8,
        },
      }),
    });
    const data = await res.json().catch(() => ({}));
    if (res.ok) {
      setOfflineResults({ winner: data.winner, results: data.results || [] });
      await loadStatus();
    } else {
      setErrorMsg(data?.detail || "Rubric scoring failed.");
    }
  };

  return (
    <div
      style={{
        background: "linear-gradient(155deg, #060a14 0%, #0f172a 100%)",
        border: "1px solid rgba(249, 115, 22, 0.42)",
        borderRadius: 18,
        padding: 16,
        color: "#F8FAFC",
        display: "flex",
        flexDirection: "column",
        gap: 14,
        boxShadow: "0 20px 55px rgba(0, 0, 0, 0.52)",
      }}
    >
      {/* Header */}
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
        <div>
          <div style={{ fontWeight: 800, fontSize: 16, color: "#F97316" }}>
            🏆 LUMO Model Benchmark &amp; Prompt Eval Arena
          </div>
          <div style={{ fontSize: 12, color: "#94A3B8" }}>
            Parallel side-by-side LLM race · Blind ELO voting · Automated multi-metric rubric assertions
          </div>
        </div>
        {onClose && (
          <button
            type="button"
            onClick={() => {
              stopBattle();
              onClose();
            }}
            style={{
              background: "rgba(255,255,255,0.06)",
              border: "1px solid rgba(255,255,255,0.12)",
              color: "#E2E8F0",
              borderRadius: 8,
              padding: "6px 10px",
              fontSize: 12,
              cursor: "pointer",
            }}
          >
            Close
          </button>
        )}
      </div>

      {/* Mode Tabs */}
      <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
        {(
          [
            ["battle", "⚔️ Live Arena Battle"],
            ["rubric", "🧪 Offline Rubric Studio"],
            ["leaderboard", "🏆 ELO Leaderboard (" + leaderboard.length + ")"],
          ] as const
        ).map(([id, label]) => (
          <button
            key={id}
            type="button"
            onClick={() => setActiveTab(id)}
            style={{
              padding: "6px 12px",
              borderRadius: 999,
              fontSize: 12.5,
              fontWeight: 700,
              cursor: "pointer",
              background: activeTab === id ? "#F97316" : "rgba(255,255,255,0.06)",
              color: activeTab === id ? "#0B1120" : "#CBD5E1",
              border: "1px solid rgba(255,255,255,0.12)",
            }}
          >
            {label}
          </button>
        ))}
      </div>

      {errorMsg && (
        <div
          style={{
            background: "rgba(239, 68, 68, 0.12)",
            border: "1px solid rgba(239, 68, 68, 0.4)",
            borderRadius: 10,
            padding: "8px 12px",
            color: "#FCA5A5",
            fontSize: 13,
          }}
        >
          {errorMsg}
        </div>
      )}

      {/* TAB 1: LIVE ARENA BATTLE */}
      {activeTab === "battle" && (
        <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
            <select
              value={modelA}
              onChange={(e) => setModelA(e.target.value)}
              style={{ background: "#111827", color: "#F8FAFC", border: "1px solid rgba(255,255,255,0.14)", borderRadius: 8, padding: "6px 10px", fontSize: 12.5 }}
            >
              {ALL_MODELS.map((m) => (
                <option key={m.slug} value={m.slug}>
                  Contender A: {m.name}
                </option>
              ))}
            </select>
            <span style={{ color: "#F97316", fontWeight: 800, fontSize: 12 }}>VS</span>
            <select
              value={modelB}
              onChange={(e) => setModelB(e.target.value)}
              style={{ background: "#111827", color: "#F8FAFC", border: "1px solid rgba(255,255,255,0.14)", borderRadius: 8, padding: "6px 10px", fontSize: 12.5 }}
            >
              {ALL_MODELS.map((m) => (
                <option key={m.slug} value={m.slug}>
                  Contender B: {m.name}
                </option>
              ))}
            </select>
            <label style={{ fontSize: 12, color: "#CBD5E1", display: "flex", alignItems: "center", gap: 5, marginLeft: "auto" }}>
              <input
                type="checkbox"
                checked={blindMode}
                onChange={(e) => setBlindMode(e.target.checked)}
              />
              🙈 Blind Mode (hide names until vote)
            </label>
          </div>

          {/* Built-in Benchmark Suite Presets */}
          {cases.length > 0 && (
            <div style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center" }}>
              <span style={{ fontSize: 11, color: "#94A3B8", fontWeight: 700 }}>BENCHMARKS:</span>
              {cases.map((c) => (
                <button
                  key={c.id}
                  type="button"
                  onClick={() => {
                    setPrompt(c.prompt);
                    setActiveRubric(c.rubric);
                  }}
                  style={{
                    background: "rgba(56, 189, 248, 0.12)",
                    border: "1px solid rgba(56, 189, 248, 0.3)",
                    color: "#7DD3FC",
                    borderRadius: 999,
                    padding: "4px 10px",
                    fontSize: 11.5,
                    cursor: "pointer",
                  }}
                >
                  ⚡ {c.title}
                </button>
              ))}
            </div>
          )}

          <div style={{ display: "flex", gap: 8 }}>
            <textarea
              rows={2}
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              placeholder="Enter any prompt to race two LUMO models side-by-side..."
              style={{
                flex: 1,
                background: "#111827",
                border: "1px solid rgba(255,255,255,0.14)",
                borderRadius: 10,
                padding: 10,
                color: "#F8FAFC",
                fontSize: 13,
              }}
            />
            <button
              type="button"
              onClick={isBattling ? stopBattle : launchBattle}
              style={{
                background: isBattling ? "#EF4444" : "linear-gradient(135deg, #F97316, #EA580C)",
                color: isBattling ? "#FFF" : "#0B1120",
                border: "none",
                borderRadius: 10,
                padding: "10px 18px",
                fontWeight: 800,
                cursor: "pointer",
                alignSelf: "flex-start",
              }}
            >
              {isBattling ? "Stop" : "⚔️ Start Battle"}
            </button>
          </div>

          {/* Side-by-Side Contender Cards */}
          {contenders.length > 0 && (
            <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(290px, 1fr))", gap: 12 }}>
              {contenders.map((c) => (
                <div
                  key={c.slot}
                  style={{
                    background: "#0F172A",
                    border: "1px solid rgba(255,255,255,0.12)",
                    borderRadius: 12,
                    padding: 12,
                    display: "flex",
                    flexDirection: "column",
                    gap: 8,
                  }}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                    <strong style={{ color: c.slot === 0 ? "#F97316" : "#38BDF8", fontSize: 13.5 }}>
                      {revealed ? c.modelSlug : c.displayName}
                    </strong>
                    <span style={{ fontSize: 11, color: "#94A3B8" }}>
                      {c.ttftMs ? "TTFT " + c.ttftMs + "ms" : "Waiting..."}
                      {c.tps ? " · " + c.tps + " tok/s" : ""}
                    </span>
                  </div>
                  {c.evaluation && (
                    <div style={{ fontSize: 11.5, color: "#4ADE80", fontWeight: 700 }}>
                      Rubric Score: {c.evaluation.overall_score}/100 ({c.evaluation.checks_passed}/{c.evaluation.checks_total} checks)
                    </div>
                  )}
                  <div style={{ maxHeight: 280, overflowY: "auto", fontSize: 12.5 }}>
                    {c.error ? (
                      <span style={{ color: "#FCA5A5" }}>{c.error}</span>
                    ) : (
                      React.createElement(Markdown, {
                        content: c.text || "_Racing..._",
                        isStreaming: c.status === "streaming",
                        onToast,
                      })
                    )}
                  </div>
                </div>
              ))}
            </div>
          )}

          {/* ELO Voting Bar */}
          <div
            style={{
              background: "rgba(255,255,255,0.03)",
              border: "1px solid rgba(255,255,255,0.1)",
              borderRadius: 12,
              padding: 10,
              display: "flex",
              justifyContent: "center",
              gap: 8,
              flexWrap: "wrap",
            }}
          >
            <button
              type="button"
              disabled={votedThisRound}
              onClick={() => castVote("a_wins")}
              style={{
                background: "rgba(249, 115, 22, 0.16)",
                border: "1px solid rgba(249, 115, 22, 0.4)",
                color: "#FDBA74",
                borderRadius: 8,
                padding: "7px 14px",
                fontWeight: 700,
                fontSize: 12.5,
                cursor: votedThisRound ? "not-allowed" : "pointer",
              }}
            >
              👈 Contender A Better
            </button>
            <button
              type="button"
              disabled={votedThisRound}
              onClick={() => castVote("tie")}
              style={{
                background: "rgba(255,255,255,0.07)",
                border: "1px solid rgba(255,255,255,0.14)",
                color: "#E2E8F0",
                borderRadius: 8,
                padding: "7px 14px",
                fontWeight: 700,
                fontSize: 12.5,
                cursor: votedThisRound ? "not-allowed" : "pointer",
              }}
            >
              🤝 Tie
            </button>
            <button
              type="button"
              disabled={votedThisRound}
              onClick={() => castVote("b_wins")}
              style={{
                background: "rgba(56, 189, 248, 0.16)",
                border: "1px solid rgba(56, 189, 248, 0.4)",
                color: "#7DD3FC",
                borderRadius: 8,
                padding: "7px 14px",
                fontWeight: 700,
                fontSize: 12.5,
                cursor: votedThisRound ? "not-allowed" : "pointer",
              }}
            >
              👉 Contender B Better
            </button>
          </div>
        </div>
      )}

      {/* TAB 2: OFFLINE RUBRIC STUDIO */}
      {activeTab === "rubric" && (
        <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
          <div style={{ display: "flex", gap: 10, flexWrap: "wrap", alignItems: "center" }}>
            <input
              type="text"
              value={mustContainInput}
              onChange={(e) => setMustContainInput(e.target.value)}
              placeholder="Required keywords (comma-separated)..."
              style={{ flex: 1, minWidth: 200, background: "#111827", border: "1px solid rgba(255,255,255,0.14)", borderRadius: 8, padding: "7px 10px", color: "#F8FAFC", fontSize: 12.5 }}
            />
            <label style={{ fontSize: 12, color: "#CBD5E1", display: "flex", gap: 4 }}>
              <input type="checkbox" checked={requireJson} onChange={(e) => setRequireJson(e.target.checked)} />
              Valid JSON
            </label>
            <label style={{ fontSize: 12, color: "#CBD5E1", display: "flex", gap: 4 }}>
              <input type="checkbox" checked={requireCode} onChange={(e) => setRequireCode(e.target.checked)} />
              Code Block
            </label>
          </div>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(260px, 1fr))", gap: 10 }}>
            <textarea
              rows={4}
              value={candAText}
              onChange={(e) => setCandAText(e.target.value)}
              placeholder="Candidate A output..."
              style={{ background: "#111827", border: "1px solid rgba(255,255,255,0.14)", borderRadius: 10, padding: 10, color: "#F8FAFC", fontSize: 12.5 }}
            />
            <textarea
              rows={4}
              value={candBText}
              onChange={(e) => setCandBText(e.target.value)}
              placeholder="Candidate B output..."
              style={{ background: "#111827", border: "1px solid rgba(255,255,255,0.14)", borderRadius: 10, padding: 10, color: "#F8FAFC", fontSize: 12.5 }}
            />
          </div>
          <button
            type="button"
            onClick={runOfflineRubricScore}
            style={{
              alignSelf: "flex-start",
              background: "#F97316",
              color: "#0B1120",
              border: "none",
              borderRadius: 8,
              padding: "8px 16px",
              fontWeight: 700,
              cursor: "pointer",
              fontSize: 13,
            }}
          >
            🧪 Evaluate Both Candidates
          </button>

          {offlineResults && (
            <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
              <div style={{ fontSize: 13, fontWeight: 800, color: "#4ADE80" }}>
                🏆 Automated Rubric Winner: {offlineResults.winner}
              </div>
              {offlineResults.results.map((r, i) => (
                <div
                  key={i}
                  style={{
                    background: "rgba(255,255,255,0.03)",
                    border: "1px solid rgba(255,255,255,0.1)",
                    borderRadius: 10,
                    padding: 10,
                    fontSize: 12,
                  }}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", fontWeight: 700 }}>
                    <span>{r.label}</span>
                    <span style={{ color: "#F97316" }}>
                      {r.evaluation.overall_score} / 100 ({r.evaluation.checks_passed}/{r.evaluation.checks_total} passed)
                    </span>
                  </div>
                  <div style={{ display: "flex", gap: 6, flexWrap: "wrap", marginTop: 6 }}>
                    {r.evaluation.checks.map((ch, ci) => (
                      <span
                        key={ci}
                        style={{
                          padding: "2px 7px",
                          borderRadius: 6,
                          fontSize: 11,
                          background: ch.passed ? "rgba(34, 197, 94, 0.14)" : "rgba(239, 68, 68, 0.14)",
                          color: ch.passed ? "#86EFAC" : "#FCA5A5",
                        }}
                      >
                        {ch.passed ? "✅" : "❌"} {ch.rule}
                      </span>
                    ))}
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {/* TAB 3: ELO LEADERBOARD */}
      {activeTab === "leaderboard" && (
        <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <span style={{ fontSize: 12, color: "#94A3B8" }}>
              Live Bradley-Terry Chess ELO ratings across LUMO model tiers
            </span>
            <button
              type="button"
              onClick={async () => {
                await fetch("/api/lumo/eval-arena", {
                  method: "POST",
                  headers: { "Content-Type": "application/json" },
                  body: JSON.stringify({ action: "reset_elo" }),
                });
                await loadStatus();
                if (onToast) onToast("ELO leaderboard reset to 1200 baseline.");
              }}
              style={{
                background: "rgba(239, 68, 68, 0.14)",
                border: "1px solid rgba(239, 68, 68, 0.35)",
                color: "#FCA5A5",
                borderRadius: 8,
                padding: "4px 10px",
                fontSize: 11.5,
                cursor: "pointer",
              }}
            >
              Reset ELO
            </button>
          </div>
          {leaderboard.map((row) => (
            <div
              key={row.slug}
              style={{
                background: "rgba(255,255,255,0.03)",
                border:
                  row.rank === 1
                    ? "1px solid rgba(249, 115, 22, 0.5)"
                    : "1px solid rgba(255,255,255,0.09)",
                borderRadius: 12,
                padding: 12,
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
                gap: 10,
                flexWrap: "wrap",
              }}
            >
              <div>
                <div style={{ fontWeight: 800, fontSize: 14 }}>
                  #{row.rank} {row.display_name}{" "}
                  <span style={{ fontSize: 11, color: "#94A3B8", fontWeight: 500 }}>({row.tier})</span>
                </div>
                <div style={{ fontSize: 11.5, color: "#CBD5E1", marginTop: 2 }}>
                  W-L-T: {row.wins}-{row.losses}-{row.ties} · Win Rate: {row.win_rate_pct}%
                  {row.avg_tps !== null ? " · " + row.avg_tps + " tok/s" : ""}
                  {row.avg_rubric_score !== null ? " · Rubric " + row.avg_rubric_score + "/100" : ""}
                </div>
              </div>
              <div style={{ textAlign: "right" }}>
                <div style={{ fontSize: 18, fontWeight: 800, color: "#F97316" }}>{row.rating}</div>
                {row.last_delta !== 0 && (
                  <div style={{ fontSize: 11, color: row.last_delta > 0 ? "#4ADE80" : "#FCA5A5" }}>
                    {row.last_delta > 0 ? "+" : ""}
                    {row.last_delta} ELO
                  </div>
                )}
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
};
