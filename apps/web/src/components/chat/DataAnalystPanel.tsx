"use client";

import React, { useRef, useState } from "react";
import { Markdown } from "./Markdown";

interface ChartSpec {
  id: string;
  title: string;
  chart_type: "bar" | "line" | "donut";
  x_label?: string;
  y_label?: string;
  labels: string[];
  values: number[];
}

interface ColumnProfile {
  name: string;
  type: string;
  missing_count: number;
  missing_pct: number;
  unique_count: number;
  min?: number;
  max?: number;
  mean?: number;
  median?: number;
  outlier_count?: number;
}

interface DatasetProfile {
  row_count: number;
  column_count: number;
  missing_pct: number;
  duplicate_rows: number;
  total_outliers: number;
  quality_score: number;
  columns: ColumnProfile[];
  correlations: Array<{ col_a: string; col_b: string; pearson_r: number }>;
  charts: ChartSpec[];
  preview_rows: Array<Record<string, unknown>>;
}

interface FullDataset {
  id: string;
  name: string;
  source_format: string;
  columns: string[];
  profile: DatasetProfile;
  cleaning_log: string[];
}

export interface DataAnalystPanelProps {
  userId?: string;
  modelSlug?: string;
  onClose?: () => void;
  onToast?: (msg: string) => void;
}

const CHART_PALETTE = ["#F97316", "#38BDF8", "#22C55E", "#A855F7", "#EAB308", "#EC4899", "#14B8A6"];

const DEFAULT_PYTHON_SCRIPT = `# Pre-loaded: rows, columns, math, statistics, Counter, defaultdict, emit_chart
by_group = defaultdict(float)
for r in rows:
    key = str(r.get(columns[1]) or "Other")
    nums = [v for v in r.values() if isinstance(v, (int, float)) and not isinstance(v, bool)]
    if nums:
        by_group[key] += float(nums[0])

ranked = sorted(by_group.items(), key=lambda x: x[1], reverse=True)[:8]
for k, v in ranked:
    print(f"{k}: {round(v, 2)}")

emit_chart("Python Custom Aggregation", "bar", [k for k, _ in ranked], [v for _, v in ranked])
result = {"groups": len(ranked), "top": ranked[0] if ranked else None}`;

const InteractiveSvgChart: React.FC<{ chart: ChartSpec }> = ({ chart }) => {
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);
  const maxVal = Math.max(1, ...chart.values.map((v) => Math.abs(v)));

  if (chart.chart_type === "donut") {
    const total = Math.max(1, chart.values.reduce((a, b) => a + Math.max(0, b), 0));
    let cumulative = 0;
    const radius = 58;
    const cx = 90;
    const cy = 90;
    const circumference = 2 * Math.PI * radius;

    return (
      <div style={{ display: "flex", alignItems: "center", gap: 16, flexWrap: "wrap" }}>
        <svg viewBox="0 0 180 180" style={{ width: 170, height: 170 }}>
          {chart.values.map((val, idx) => {
            const frac = Math.max(0, val) / total;
            const dash = frac * circumference;
            const offset = -cumulative * circumference;
            cumulative += frac;
            return (
              <circle
                key={idx}
                cx={cx}
                cy={cy}
                r={radius}
                fill="none"
                stroke={CHART_PALETTE[idx % CHART_PALETTE.length]}
                strokeWidth={hoveredIdx === idx ? 26 : 21}
                strokeDasharray={dash + " " + circumference}
                strokeDashoffset={offset}
                transform="rotate(-90 90 90)"
                style={{ transition: "stroke-width 0.2s ease", cursor: "pointer" }}
                onMouseEnter={() => setHoveredIdx(idx)}
                onMouseLeave={() => setHoveredIdx(null)}
              />
            );
          })}
          <text x="90" y="88" textAnchor="middle" fill="#F8FAFC" fontSize="13" fontWeight="800">
            {hoveredIdx !== null ? chart.values[hoveredIdx] : Math.round(total)}
          </text>
          <text x="90" y="104" textAnchor="middle" fill="#94A3B8" fontSize="9">
            {hoveredIdx !== null ? chart.labels[hoveredIdx].slice(0, 12) : "TOTAL"}
          </text>
        </svg>
        <div style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 12 }}>
          {chart.labels.map((lbl, idx) => (
            <div key={idx} style={{ display: "flex", alignItems: "center", gap: 6 }}>
              <span
                style={{
                  width: 9,
                  height: 9,
                  borderRadius: 2,
                  background: CHART_PALETTE[idx % CHART_PALETTE.length],
                  display: "inline-block",
                }}
              />
              <span style={{ color: "#E2E8F0" }}>{lbl}:</span>
              <strong style={{ color: "#F8FAFC" }}>
                {chart.values[idx]} ({Math.round((chart.values[idx] / total) * 100)}%)
              </strong>
            </div>
          ))}
        </div>
      </div>
    );
  }

  if (chart.chart_type === "line") {
    const w = 460;
    const h = 185;
    const pad = 28;
    const stepX = chart.values.length > 1 ? (w - pad * 2) / (chart.values.length - 1) : 0;
    const points = chart.values.map((v, i) => {
      const x = pad + i * stepX;
      const y = h - pad - (Math.max(0, v) / maxVal) * (h - pad * 2);
      return { x, y, v, label: chart.labels[i] };
    });
    const polyline = points.map((p) => p.x + "," + p.y).join(" ");
    const areaPath =
      points.length > 0
        ? "M " +
          points[0].x +
          " " +
          (h - pad) +
          " L " +
          points.map((p) => p.x + " " + p.y).join(" L ") +
          " L " +
          points[points.length - 1].x +
          " " +
          (h - pad) +
          " Z"
        : "";

    return (
      <svg viewBox={"0 0 " + w + " " + h} style={{ width: "100%", height: 190 }}>
        <defs>
          <linearGradient id="lumoAreaGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#38BDF8" stopOpacity="0.45" />
            <stop offset="100%" stopColor="#38BDF8" stopOpacity="0.02" />
          </linearGradient>
        </defs>
        {areaPath && <path d={areaPath} fill="url(#lumoAreaGrad)" />}
        <polyline fill="none" stroke="#38BDF8" strokeWidth="2.5" points={polyline} />
        {points.map((p, idx) => (
          <g
            key={idx}
            style={{ cursor: "pointer" }}
            onMouseEnter={() => setHoveredIdx(idx)}
            onMouseLeave={() => setHoveredIdx(null)}
          >
            <circle cx={p.x} cy={p.y} r={hoveredIdx === idx ? 6 : 4} fill="#F97316" />
            {hoveredIdx === idx && (
              <text x={p.x} y={Math.max(14, p.y - 10)} textAnchor="middle" fill="#F8FAFC" fontSize="10" fontWeight="700">
                {p.label}: {p.v}
              </text>
            )}
          </g>
        ))}
      </svg>
    );
  }

  // Default: Animated Bar Chart
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 7 }}>
      {chart.labels.map((lbl, idx) => {
        const val = chart.values[idx] ?? 0;
        const pct = Math.max(4, Math.round((Math.abs(val) / maxVal) * 100));
        return (
          <div
            key={idx}
            onMouseEnter={() => setHoveredIdx(idx)}
            onMouseLeave={() => setHoveredIdx(null)}
            style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 12 }}
          >
            <span style={{ width: 92, color: "#CBD5E1", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
              {lbl}
            </span>
            <div style={{ flex: 1, height: 14, background: "rgba(255,255,255,0.06)", borderRadius: 6, overflow: "hidden" }}>
              <div
                style={{
                  width: pct + "%",
                  height: "100%",
                  background:
                    hoveredIdx === idx
                      ? "linear-gradient(90deg, #FB923C, #38BDF8)"
                      : CHART_PALETTE[idx % CHART_PALETTE.length],
                  borderRadius: 6,
                  transition: "width 0.5s ease",
                }}
              />
            </div>
            <strong style={{ minWidth: 68, textAlign: "right", color: "#F8FAFC" }}>
              {val.toLocaleString()}
            </strong>
          </div>
        );
      })}
    </div>
  );
};

export const DataAnalystPanel: React.FC<DataAnalystPanelProps> = ({
  userId = "default",
  modelSlug = "lumo-pro-ultra",
  onClose,
  onToast,
}) => {
  const [dataset, setDataset] = useState<FullDataset | null>(null);
  const [activeTab, setActiveTab] = useState<"charts" | "profile" | "python" | "ai">("charts");
  const [pythonCode, setPythonCode] = useState(DEFAULT_PYTHON_SCRIPT);
  const [pythonStdout, setPythonStdout] = useState("");
  const [pythonCharts, setPythonCharts] = useState<ChartSpec[]>([]);
  const [question, setQuestion] = useState("");
  const [aiAnswer, setAiAnswer] = useState("");
  const [isStreamingAi, setIsStreamingAi] = useState(false);
  const [busy, setBusy] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const loadSample = async () => {
    setBusy("sample");
    setErrorMsg(null);
    try {
      const res = await fetch("/api/lumo/data-analyst", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action: "sample", user_id: userId }),
      });
      const data = await res.json().catch(() => ({}));
      if (res.ok && data?.dataset) {
        setDataset(data.dataset as FullDataset);
        setPythonCharts([]);
        setPythonStdout("");
        setAiAnswer("");
        if (onToast) onToast("Sample Indian SaaS dataset loaded & profiled!");
      } else {
        setErrorMsg(data?.detail || "Could not load sample dataset.");
      }
    } finally {
      setBusy(null);
    }
  };

  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setBusy("upload");
    setErrorMsg(null);
    try {
      const ext = (file.name.split(".").pop() || "csv").toLowerCase();
      let content = "";
      let sourceFormat: "csv" | "tsv" | "json" | "xlsx" = "csv";

      if (ext === "xlsx") {
        sourceFormat = "xlsx";
        content = await new Promise<string>((resolve, reject) => {
          const reader = new FileReader();
          reader.onload = () => resolve(String(reader.result || ""));
          reader.onerror = () => reject(new Error("Failed to read Excel file."));
          reader.readAsDataURL(file);
        });
      } else {
        sourceFormat = ext === "json" ? "json" : ext === "tsv" ? "tsv" : "csv";
        content = await file.text();
      }

      const res = await fetch("/api/lumo/data-analyst", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          action: "ingest",
          user_id: userId,
          name: file.name,
          source_format: sourceFormat,
          content,
        }),
      });
      const data = await res.json().catch(() => ({}));
      if (res.ok && data?.dataset) {
        setDataset(data.dataset as FullDataset);
        setPythonCharts([]);
        setPythonStdout("");
        if (onToast) onToast("Uploaded & profiled " + file.name);
      } else {
        setErrorMsg(data?.detail || "Dataset ingestion failed.");
      }
    } finally {
      setBusy(null);
    }
  };

  const runClean = async (ops: string[]) => {
    if (!dataset) return;
    setBusy("clean");
    setErrorMsg(null);
    try {
      const res = await fetch("/api/lumo/data-analyst", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          action: "clean",
          dataset_id: dataset.id,
          operations: ops,
        }),
      });
      const data = await res.json().catch(() => ({}));
      if (res.ok && data?.dataset) {
        setDataset(data.dataset as FullDataset);
        if (onToast) onToast("Dataset cleaned & re-profiled!");
      } else {
        setErrorMsg(data?.detail || "Cleaning failed.");
      }
    } finally {
      setBusy(null);
    }
  };

  const runPythonSandbox = async () => {
    if (!dataset || !pythonCode.trim()) return;
    setBusy("python");
    setErrorMsg(null);
    try {
      const res = await fetch("/api/lumo/data-analyst", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          action: "run_python",
          dataset_id: dataset.id,
          code: pythonCode,
        }),
      });
      const data = await res.json().catch(() => ({}));
      if (res.ok) {
        setPythonStdout(
          (data.stdout || "(No stdout)") +
            (data.result !== null && data.result !== undefined
              ? "\n\nresult = " + JSON.stringify(data.result, null, 2)
              : "")
        );
        if (Array.isArray(data.charts) && data.charts.length > 0) {
          setPythonCharts(data.charts);
        }
        if (onToast) onToast("Python sandbox ran in " + String(data.latency_ms || 0) + "ms");
      } else {
        setErrorMsg(data?.detail || "Python execution error.");
      }
    } finally {
      setBusy(null);
    }
  };

  const askAiAnalyst = async () => {
    if (!dataset || question.trim().length < 2 || isStreamingAi) return;
    setIsStreamingAi(true);
    setErrorMsg(null);
    setAiAnswer("");

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      const res = await fetch("/api/lumo/data-analyst", {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
        body: JSON.stringify({
          action: "ask",
          dataset_id: dataset.id,
          question: question.trim(),
          model_slug: modelSlug,
        }),
        signal: controller.signal,
      });

      if (!res.ok || !res.body) {
        const errData = await res.json().catch(() => ({}));
        setErrorMsg(errData?.detail || "AI Analyst failed.");
        setIsStreamingAi(false);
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
            if (currentEvent === "token" && typeof payload.delta === "string") {
              setAiAnswer((prev) => prev + payload.delta);
            } else if (currentEvent === "error") {
              setErrorMsg(payload.error || payload.code || "AI Analyst error.");
            }
          } catch {}
        }
      }
    } catch (err) {
      if ((err as Error)?.name !== "AbortError") {
        setErrorMsg((err as Error)?.message || "Connection interrupted.");
      }
    } finally {
      setIsStreamingAi(false);
      abortRef.current = null;
    }
  };

  const allCharts = [...(dataset?.profile.charts || []), ...pythonCharts];

  return (
    <div
      style={{
        background: "linear-gradient(155deg, #070b14 0%, #0f172a 100%)",
        border: "1px solid rgba(249, 115, 22, 0.42)",
        borderRadius: 18,
        padding: 16,
        color: "#F8FAFC",
        display: "flex",
        flexDirection: "column",
        gap: 14,
        boxShadow: "0 20px 55px rgba(0, 0, 0, 0.5)",
      }}
    >
      {/* Header */}
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
        <div>
          <div style={{ fontWeight: 800, fontSize: 16, color: "#F97316" }}>
            📊 LUMO Data Analyst Mode (CSV / Excel / JSON → Charts & Python)
          </div>
          <div style={{ fontSize: 12, color: "#94A3B8" }}>
            Statistical profiling · 1-click data cleaning · AST-sandboxed Python · Live SVG charts
          </div>
        </div>
        <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
          <input
            ref={fileInputRef}
            type="file"
            accept=".csv,.tsv,.json,.xlsx"
            style={{ display: "none" }}
            onChange={handleFileUpload}
          />
          <button
            type="button"
            disabled={busy !== null}
            onClick={() => fileInputRef.current?.click()}
            style={{
              background: "linear-gradient(135deg, #F97316, #EA580C)",
              color: "#0B1120",
              border: "none",
              borderRadius: 8,
              padding: "6px 12px",
              fontSize: 12,
              fontWeight: 700,
              cursor: "pointer",
            }}
          >
            {busy === "upload" ? "Parsing..." : "⬆ Upload CSV/Excel/JSON"}
          </button>
          <button
            type="button"
            disabled={busy !== null}
            onClick={loadSample}
            style={{
              background: "rgba(56, 189, 248, 0.16)",
              border: "1px solid rgba(56, 189, 248, 0.35)",
              color: "#7DD3FC",
              borderRadius: 8,
              padding: "6px 10px",
              fontSize: 12,
              fontWeight: 600,
              cursor: "pointer",
            }}
          >
            {busy === "sample" ? "Loading..." : "⚡ Load Sample Data"}
          </button>
          {onClose && (
            <button
              type="button"
              onClick={onClose}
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

      {!dataset ? (
        <div
          style={{
            background: "rgba(255,255,255,0.03)",
            border: "1px dashed rgba(255,255,255,0.18)",
            borderRadius: 14,
            padding: 28,
            textAlign: "center",
            color: "#94A3B8",
            fontSize: 13.5,
          }}
        >
          Upload any <strong>.csv</strong>, <strong>.xlsx</strong>, or <strong>.json</strong> file above — or click{" "}
          <strong>Load Sample Data</strong> to inspect live KPIs, interactive charts, and Python sandbox execution.
        </div>
      ) : (
        <>
          {/* KPI Telemetry Cards */}
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(135px, 1fr))", gap: 8 }}>
            {[
              ["Dataset", dataset.name, "#F97316"],
              ["Rows × Cols", dataset.profile.row_count + " × " + dataset.profile.column_count, "#38BDF8"],
              ["Quality Score", dataset.profile.quality_score + " / 100", "#22C55E"],
              ["Missing Cells", dataset.profile.missing_pct + "%", "#EAB308"],
              ["IQR Outliers", String(dataset.profile.total_outliers), "#F472B6"],
            ].map(([lbl, val, col]) => (
              <div
                key={lbl}
                style={{
                  background: "rgba(255,255,255,0.03)",
                  border: "1px solid rgba(255,255,255,0.09)",
                  borderRadius: 10,
                  padding: 10,
                }}
              >
                <div style={{ fontSize: 11, color: "#94A3B8", textTransform: "uppercase" }}>{lbl}</div>
                <div style={{ fontSize: 15, fontWeight: 800, color: col, marginTop: 3, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                  {val}
                </div>
              </div>
            ))}
          </div>

          {/* 1-Click Data Cleaning & Workspace Tabs */}
          <div style={{ display: "flex", justifyContent: "space-between", flexWrap: "wrap", gap: 8 }}>
            <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
              {(
                [
                  ["charts", "📈 Interactive Charts (" + allCharts.length + ")"],
                  ["profile", "🔬 Stats & Correlations"],
                  ["python", "🐍 Python Sandbox"],
                  ["ai", "🤖 AI Analyst Q&A"],
                ] as const
              ).map(([tab, label]) => (
                <button
                  key={tab}
                  type="button"
                  onClick={() => setActiveTab(tab)}
                  style={{
                    padding: "6px 11px",
                    borderRadius: 999,
                    fontSize: 12,
                    fontWeight: 600,
                    cursor: "pointer",
                    background: activeTab === tab ? "#F97316" : "rgba(255,255,255,0.06)",
                    color: activeTab === tab ? "#0B1120" : "#CBD5E1",
                    border: "1px solid rgba(255,255,255,0.12)",
                  }}
                >
                  {label}
                </button>
              ))}
            </div>

            <button
              type="button"
              disabled={busy === "clean"}
              onClick={() => runClean(["trim_whitespace", "drop_empty_rows", "drop_duplicates", "fill_median"])}
              style={{
                background: "rgba(34, 197, 94, 0.16)",
                border: "1px solid rgba(34, 197, 94, 0.35)",
                color: "#86EFAC",
                borderRadius: 8,
                padding: "5px 10px",
                fontSize: 12,
                fontWeight: 600,
                cursor: "pointer",
              }}
            >
              {busy === "clean" ? "Cleaning..." : "🧹 Auto-Clean Data"}
            </button>
          </div>

          {/* TAB 1: Interactive SVG Charts */}
          {activeTab === "charts" && (
            <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(290px, 1fr))", gap: 12 }}>
              {allCharts.map((ch) => (
                <div
                  key={ch.id}
                  style={{
                    background: "#0F172A",
                    border: "1px solid rgba(255,255,255,0.1)",
                    borderRadius: 12,
                    padding: 12,
                    display: "flex",
                    flexDirection: "column",
                    gap: 10,
                  }}
                >
                  <div style={{ fontSize: 13, fontWeight: 700, color: "#FDBA74" }}>{ch.title}</div>
                  {React.createElement(InteractiveSvgChart, { chart: ch })}
                </div>
              ))}
            </div>
          )}

          {/* TAB 2: Column Statistics & Correlations */}
          {activeTab === "profile" && (
            <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
              <div style={{ overflowX: "auto" }}>
                <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 12 }}>
                  <thead>
                    <tr style={{ borderBottom: "1px solid rgba(255,255,255,0.12)", color: "#94A3B8", textAlign: "left" }}>
                      <th style={{ padding: 6 }}>Column</th>
                      <th style={{ padding: 6 }}>Type</th>
                      <th style={{ padding: 6 }}>Unique</th>
                      <th style={{ padding: 6 }}>Missing</th>
                      <th style={{ padding: 6 }}>Min / Max</th>
                      <th style={{ padding: 6 }}>Mean / Median</th>
                      <th style={{ padding: 6 }}>Outliers</th>
                    </tr>
                  </thead>
                  <tbody>
                    {dataset.profile.columns.map((c) => (
                      <tr key={c.name} style={{ borderBottom: "1px solid rgba(255,255,255,0.06)" }}>
                        <td style={{ padding: 6, fontWeight: 700, color: "#F8FAFC" }}>{c.name}</td>
                        <td style={{ padding: 6, color: "#38BDF8" }}>{c.type}</td>
                        <td style={{ padding: 6 }}>{c.unique_count}</td>
                        <td style={{ padding: 6 }}>{c.missing_pct}%</td>
                        <td style={{ padding: 6 }}>
                          {c.min !== undefined ? c.min + " / " + c.max : "—"}
                        </td>
                        <td style={{ padding: 6 }}>
                          {c.mean !== undefined ? c.mean + " / " + c.median : "—"}
                        </td>
                        <td style={{ padding: 6, color: (c.outlier_count || 0) > 0 ? "#F472B6" : "#94A3B8" }}>
                          {c.outlier_count ?? 0}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              {dataset.profile.correlations.length > 0 && (
                <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                  {dataset.profile.correlations.slice(0, 6).map((corr, i) => (
                    <span
                      key={i}
                      style={{
                        background:
                          Math.abs(corr.pearson_r) >= 0.6
                            ? "rgba(249, 115, 22, 0.16)"
                            : "rgba(255,255,255,0.05)",
                        border: "1px solid rgba(255,255,255,0.12)",
                        borderRadius: 8,
                        padding: "4px 9px",
                        fontSize: 11.5,
                      }}
                    >
                      {corr.col_a} ↔ {corr.col_b}:{" "}
                      <strong style={{ color: corr.pearson_r >= 0 ? "#4ADE80" : "#FCA5A5" }}>
                        r = {corr.pearson_r}
                      </strong>
                    </span>
                  ))}
                </div>
              )}
            </div>
          )}

          {/* TAB 3: AST-Sandboxed Python Notebook */}
          {activeTab === "python" && (
            <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
              <textarea
                rows={8}
                value={pythonCode}
                onChange={(e) => setPythonCode(e.target.value)}
                spellCheck={false}
                style={{
                  background: "#020617",
                  border: "1px solid rgba(255,255,255,0.14)",
                  borderRadius: 10,
                  padding: 10,
                  color: "#E2E8F0",
                  fontFamily: "monospace",
                  fontSize: 12.5,
                }}
              />
              <button
                type="button"
                disabled={busy === "python"}
                onClick={runPythonSandbox}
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
                {busy === "python" ? "Running..." : "▶ Run in Python Sandbox"}
              </button>
              {pythonStdout && (
                <pre
                  style={{
                    background: "#020617",
                    border: "1px solid rgba(34, 197, 94, 0.3)",
                    borderRadius: 10,
                    padding: 10,
                    fontSize: 12,
                    color: "#86EFAC",
                    overflowX: "auto",
                  }}
                >
                  {pythonStdout}
                </pre>
              )}
            </div>
          )}

          {/* TAB 4: Streaming AI Data Analyst */}
          {activeTab === "ai" && (
            <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
              <div style={{ display: "flex", gap: 8 }}>
                <input
                  type="text"
                  value={question}
                  onChange={(e) => setQuestion(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" && !isStreamingAi) askAiAnalyst();
                  }}
                  placeholder="Ask anything about this dataset (e.g. Which channel gives best ROI?)..."
                  style={{
                    flex: 1,
                    background: "#111827",
                    border: "1px solid rgba(255,255,255,0.14)",
                    borderRadius: 10,
                    padding: "9px 12px",
                    color: "#F8FAFC",
                    fontSize: 13.5,
                  }}
                />
                <button
                  type="button"
                  onClick={
                    isStreamingAi
                      ? () => {
                          abortRef.current?.abort();
                          setIsStreamingAi(false);
                        }
                      : askAiAnalyst
                  }
                  style={{
                    background: isStreamingAi ? "#EF4444" : "#F97316",
                    color: isStreamingAi ? "#FFF" : "#0B1120",
                    border: "none",
                    borderRadius: 10,
                    padding: "9px 16px",
                    fontWeight: 700,
                    cursor: "pointer",
                  }}
                >
                  {isStreamingAi ? "Stop" : "Ask Analyst"}
                </button>
              </div>
              {aiAnswer && (
                <div
                  style={{
                    background: "#0F172A",
                    border: "1px solid rgba(255,255,255,0.1)",
                    borderRadius: 12,
                    padding: 14,
                  }}
                >
                  {React.createElement(Markdown, {
                    content: aiAnswer,
                    isStreaming: isStreamingAi,
                    onToast,
                  })}
                </div>
              )}
            </div>
          )}
        </>
      )}
    
      {aiAnswer && (<button type="button" onClick={() => window.dispatchEvent(new CustomEvent("lumo:chat-result", { detail: { userText: "Data Analyst Report", assistantText: `### Data Analyst Report\n\n${aiAnswer}`, toast: "Data Analyst Report sent to chat" } }))} style={{ marginTop: 10, padding: "8px 14px", borderRadius: 10, border: "1px solid var(--lumo-primary)", background: "var(--lumo-primary)", color: "#fff", fontSize: 12.5, fontWeight: 600, cursor: "pointer" }}>Send to Main Chat →</button>)}
    </div>
  );
};
