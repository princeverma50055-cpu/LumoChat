"use client";

import React, { useCallback, useEffect, useState } from "react";

type QuantFormat = "FP16" | "Q8_0" | "Q4_K_M" | "AWQ_4BIT" | "IQ3_XXS";
type DeployTarget = "vllm_docker" | "llama_cpp" | "ollama" | "lumo_env";

interface ModelCatalogItem {
  id: string;
  name: string;
  hf_repo: string;
  ollama_tag: string;
  lumo_profile: string;
  params_b: number;
  max_context: number;
  category: string;
  highlights: string;
}

interface VramCalculation {
  quantization: QuantFormat;
  context_length: number;
  concurrent_users: number;
  breakdown_gb: {
    weights_gb: number;
    kv_cache_gb: number;
    cuda_overhead_gb: number;
    total_vram_gb: number;
  };
  recommendation: {
    gpu_name: string;
    gpu_vram_gb: number;
    headroom_gb: number;
    tensor_parallel_size: number;
    estimated_tps: number;
    est_cost_per_hour_inr: number;
    est_cost_per_hour_usd: number;
  };
}

interface InferenceNodeItem {
  id: string;
  name: string;
  base_url: string;
  backend_engine: string;
  gpu_label: string;
  status: string;
  latency_ms: number | null;
  discovered_models: string[];
  last_error: string | null;
}

export interface ModelHubPanelProps {
  onClose?: () => void;
  onToast?: (msg: string) => void;
}

export const ModelHubPanel: React.FC<ModelHubPanelProps> = ({ onClose, onToast }) => {
  const [activeTab, setActiveTab] = useState<"vram" | "deploy" | "nodes">("vram");
  const [catalog, setCatalog] = useState<ModelCatalogItem[]>([]);
  const [nodes, setNodes] = useState<InferenceNodeItem[]>([]);
  const [runtimeLabel, setRuntimeLabel] = useState("MODEL NOT CONFIGURED");

  // VRAM & Deploy state
  const [selectedModelId, setSelectedModelId] = useState("qwen2.5-coder-14b");
  const [quant, setQuant] = useState<QuantFormat>("Q4_K_M");
  const [ctxLen, setCtxLen] = useState(16384);
  const [usersCount, setUsersCount] = useState(2);
  const [kvFp8, setKvFp8] = useState(true);
  const [vramCalc, setVramCalc] = useState<VramCalculation | null>(null);

  const [deployTarget, setDeployTarget] = useState<DeployTarget>("vllm_docker");
  const [deployCode, setDeployCode] = useState("");
  const [deployFilename, setDeployFilename] = useState("docker-compose.lumo-vllm.yml");

  // Register Node state
  const [nodeName, setNodeName] = useState("");
  const [nodeUrl, setNodeUrl] = useState("http://");
  const [nodeEngine, setNodeEngine] = useState<"vllm" | "llamacpp" | "ollama">("vllm");
  const [nodeGpu, setNodeGpu] = useState("RTX 4090 24GB");
  const [busy, setBusy] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const loadHub = useCallback(async () => {
    try {
      const res = await fetch("/api/lumo/model-hub");
      const data = await res.json().catch(() => null);
      if (res.ok && data) {
        if (Array.isArray(data.catalog)) setCatalog(data.catalog);
        if (Array.isArray(data.nodes)) setNodes(data.nodes);
        if (typeof data.runtime_status_label === "string") {
          setRuntimeLabel(data.runtime_status_label);
        }
      }
    } catch {}
  }, []);

  const recomputeVram = useCallback(async () => {
    try {
      const res = await fetch("/api/lumo/model-hub", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          action: "vram_calc",
          model_id: selectedModelId,
          quantization: quant,
          context_length: ctxLen,
          concurrent_users: usersCount,
          kv_cache_fp8: kvFp8,
        }),
      });
      const data = await res.json().catch(() => null);
      if (res.ok && data?.breakdown_gb) {
        setVramCalc(data as VramCalculation);
      }
    } catch {}
  }, [selectedModelId, quant, ctxLen, usersCount, kvFp8]);

  const fetchDeployConfig = useCallback(async () => {
    try {
      const res = await fetch("/api/lumo/model-hub", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          action: "deploy_config",
          model_id: selectedModelId,
          target: deployTarget,
          quantization: quant,
          context_length: ctxLen,
          port: 8000,
        }),
      });
      const data = await res.json().catch(() => null);
      if (res.ok && typeof data?.code === "string") {
        setDeployCode(data.code);
        setDeployFilename(String(data.filename || "deploy.txt"));
      }
    } catch {}
  }, [selectedModelId, deployTarget, quant, ctxLen]);

  useEffect(() => {
    loadHub();
  }, [loadHub]);

  useEffect(() => {
    recomputeVram();
  }, [recomputeVram]);

  useEffect(() => {
    fetchDeployConfig();
  }, [fetchDeployConfig]);

  const addNode = async () => {
    if (nodeName.trim().length < 2 || !nodeUrl.startsWith("http")) return;
    setBusy("add_node");
    setErrorMsg(null);
    try {
      const res = await fetch("/api/lumo/model-hub", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          action: "register_node",
          name: nodeName.trim(),
          base_url: nodeUrl.trim(),
          backend_engine: nodeEngine,
          gpu_label: nodeGpu.trim() || "Self-Hosted GPU",
        }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        setErrorMsg(data?.detail || "Could not register inference node.");
      } else {
        setNodeName("");
        setNodeUrl("http://");
        await loadHub();
        if (onToast) onToast("GPU node registered & probed!");
      }
    } finally {
      setBusy(null);
    }
  };

  const probeNode = async (id: string) => {
    setBusy(id);
    try {
      await fetch("/api/lumo/model-hub", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action: "probe_node", node_id: id }),
      });
      await loadHub();
    } finally {
      setBusy(null);
    }
  };

  const removeNode = async (id: string) => {
    setBusy(id);
    try {
      await fetch("/api/lumo/model-hub?node_id=" + encodeURIComponent(id), { method: "DELETE" });
      await loadHub();
    } finally {
      setBusy(null);
    }
  };

  const copyDeploy = async () => {
    if (!deployCode) return;
    try {
      await navigator.clipboard.writeText(deployCode);
      if (onToast) onToast("Copied " + deployFilename + " to clipboard!");
    } catch {}
  };

  const downloadDeploy = () => {
    if (!deployCode) return;
    const blob = new Blob([deployCode], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = deployFilename;
    a.click();
    URL.revokeObjectURL(url);
  };

  const selectedSpec = catalog.find((m) => m.id === selectedModelId);
  const gpuCap = vramCalc?.recommendation.gpu_vram_gb || 24;
  const wPct = vramCalc ? Math.min(100, (vramCalc.breakdown_gb.weights_gb / gpuCap) * 100) : 0;
  const kvPct = vramCalc ? Math.min(100 - wPct, (vramCalc.breakdown_gb.kv_cache_gb / gpuCap) * 100) : 0;
  const ohPct = vramCalc ? Math.min(100 - wPct - kvPct, (vramCalc.breakdown_gb.cuda_overhead_gb / gpuCap) * 100) : 0;

  return (
    <div
      style={{
        background: "linear-gradient(155deg, #050912 0%, #0f172a 100%)",
        border: "1px solid rgba(249, 115, 22, 0.45)",
        borderRadius: 18,
        padding: 16,
        color: "#F8FAFC",
        display: "flex",
        flexDirection: "column",
        gap: 14,
        boxShadow: "0 20px 55px rgba(0, 0, 0, 0.55)",
      }}
    >
      {/* Header */}
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
        <div>
          <div style={{ fontWeight: 800, fontSize: 16, color: "#F97316" }}>
            🚀 LUMO Self-Hosted Model Hub, GPU/VRAM Calculator & Cluster Deployer
          </div>
          <div style={{ fontSize: 12, color: "#94A3B8" }}>
            Open-weights catalog · Physics VRAM & KV-cache sizing · 1-click vLLM / llama.cpp / Ollama blueprints
          </div>
        </div>
        <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
          <span
            style={{
              background: runtimeLabel === "READY" ? "rgba(34, 197, 94, 0.16)" : "rgba(249, 115, 22, 0.16)",
              border: "1px solid rgba(255,255,255,0.14)",
              color: runtimeLabel === "READY" ? "#4ADE80" : "#FDBA74",
              borderRadius: 999,
              padding: "4px 10px",
              fontSize: 11,
              fontWeight: 700,
            }}
          >
            {runtimeLabel}
          </span>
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

      {/* Tabs */}
      <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
        {(
          [
            ["vram", "🧮 VRAM & GPU Calculator"],
            ["deploy", "⚡ 1-Click Deploy Blueprints"],
            ["nodes", "🖥️ GPU Worker Nodes (" + nodes.length + ")"],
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

      {/* Shared Model & Quantization Selector */}
      <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
        <select
          value={selectedModelId}
          onChange={(e) => setSelectedModelId(e.target.value)}
          style={{
            flex: 2,
            minWidth: 220,
            background: "#111827",
            border: "1px solid rgba(255,255,255,0.14)",
            borderRadius: 8,
            padding: "7px 10px",
            color: "#F8FAFC",
            fontSize: 12.5,
          }}
        >
          {catalog.map((m) => (
            <option key={m.id} value={m.id}>
              {m.name} ({m.params_b}B → {m.lumo_profile})
            </option>
          ))}
        </select>

        <select
          value={quant}
          onChange={(e) => setQuant(e.target.value as QuantFormat)}
          style={{
            background: "#111827",
            border: "1px solid rgba(255,255,255,0.14)",
            borderRadius: 8,
            padding: "7px 10px",
            color: "#F8FAFC",
            fontSize: 12.5,
          }}
        >
          <option value="Q4_K_M">Q4_K_M (4.85-bit GGUF)</option>
          <option value="AWQ_4BIT">AWQ 4-Bit (vLLM Fast)</option>
          <option value="Q8_0">Q8_0 (8.5-bit High Precision)</option>
          <option value="FP16">FP16 (Full 16-bit Weights)</option>
          <option value="IQ3_XXS">IQ3_XXS (Ultra-Compact)</option>
        </select>

        <select
          value={ctxLen}
          onChange={(e) => setCtxLen(Number(e.target.value))}
          style={{
            background: "#111827",
            border: "1px solid rgba(255,255,255,0.14)",
            borderRadius: 8,
            padding: "7px 10px",
            color: "#F8FAFC",
            fontSize: 12.5,
          }}
        >
          <option value={4096}>4K Context</option>
          <option value={8192}>8K Context</option>
          <option value={16384}>16K Context</option>
          <option value={32768}>32K Context</option>
          <option value={65536}>64K Context</option>
          <option value={131072}>128K Context</option>
        </select>
      </div>

      {selectedSpec && (
        <div style={{ fontSize: 12, color: "#CBD5E1" }}>
          <strong>HuggingFace:</strong> <code>{selectedSpec.hf_repo}</code> ·{" "}
          <strong>Maps to:</strong> <span style={{ color: "#F97316", fontWeight: 700 }}>{selectedSpec.lumo_profile}</span> ·{" "}
          {selectedSpec.highlights}
        </div>
      )}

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

      {/* TAB 1: VRAM & GPU CALCULATOR */}
      {activeTab === "vram" && vramCalc && (
        <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          <div style={{ display: "flex", gap: 14, flexWrap: "wrap", alignItems: "center", fontSize: 12, color: "#CBD5E1" }}>
            <label style={{ display: "flex", alignItems: "center", gap: 6 }}>
              Concurrent Streams: <strong>{usersCount}</strong>
              <input
                type="range"
                min={1}
                max={16}
                value={usersCount}
                onChange={(e) => setUsersCount(Number(e.target.value))}
              />
            </label>
            <label style={{ display: "flex", alignItems: "center", gap: 5 }}>
              <input
                type="checkbox"
                checked={kvFp8}
                onChange={(e) => setKvFp8(e.target.checked)}
              />
              FP8 KV-Cache Quantization (saves 50% context RAM)
            </label>
          </div>

          {/* Stacked Animated VRAM Bar */}
          <div
            style={{
              background: "#0F172A",
              border: "1px solid rgba(255,255,255,0.1)",
              borderRadius: 12,
              padding: 12,
              display: "flex",
              flexDirection: "column",
              gap: 8,
            }}
          >
            <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12.5 }}>
              <span>
                <strong>Total VRAM Required:</strong>{" "}
                <span style={{ color: "#F97316", fontWeight: 800 }}>
                  {vramCalc.breakdown_gb.total_vram_gb} GB
                </span>{" "}
                / {vramCalc.recommendation.gpu_vram_gb} GB ({vramCalc.recommendation.headroom_gb} GB free headroom)
              </span>
              <span style={{ color: "#4ADE80", fontWeight: 700 }}>
                ~{vramCalc.recommendation.estimated_tps} tok/s
              </span>
            </div>

            <div style={{ display: "flex", height: 14, borderRadius: 999, overflow: "hidden", background: "#1E293B" }}>
              <div style={{ width: wPct + "%", background: "#F97316", transition: "width 0.4s ease" }} title="Model Weights" />
              <div style={{ width: kvPct + "%", background: "#38BDF8", transition: "width 0.4s ease" }} title="KV Cache" />
              <div style={{ width: ohPct + "%", background: "#A855F7", transition: "width 0.4s ease" }} title="CUDA Overhead" />
            </div>

            <div style={{ display: "flex", gap: 14, flexWrap: "wrap", fontSize: 11.5, color: "#94A3B8" }}>
              <span>
                <span style={{ color: "#F97316" }}>●</span> Weights: {vramCalc.breakdown_gb.weights_gb} GB
              </span>
              <span>
                <span style={{ color: "#38BDF8" }}>●</span> KV Cache: {vramCalc.breakdown_gb.kv_cache_gb} GB
              </span>
              <span>
                <span style={{ color: "#A855F7" }}>●</span> CUDA Overhead: {vramCalc.breakdown_gb.cuda_overhead_gb} GB
              </span>
            </div>
          </div>

          {/* Hardware Recommendation Card */}
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(180px, 1fr))", gap: 8 }}>
            {[
              ["Recommended GPU", vramCalc.recommendation.gpu_name, "#F97316"],
              ["Tensor Parallel", "TP = " + vramCalc.recommendation.tensor_parallel_size + " GPU(s)", "#38BDF8"],
              ["Throughput", vramCalc.recommendation.estimated_tps + " tokens/sec", "#22C55E"],
              [
                "Est. Cloud GPU Cost",
                "₹" + vramCalc.recommendation.est_cost_per_hour_inr + "/hr ($" + vramCalc.recommendation.est_cost_per_hour_usd + ")",
                "#EAB308",
              ],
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
                <div style={{ fontSize: 14, fontWeight: 800, color: col, marginTop: 3 }}>{val}</div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* TAB 2: 1-CLICK DEPLOY BLUEPRINTS */}
      {activeTab === "deploy" && (
        <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
          <div style={{ display: "flex", justifyContent: "space-between", flexWrap: "wrap", gap: 8 }}>
            <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
              {(
                [
                  ["vllm_docker", "vLLM Docker Compose"],
                  ["llama_cpp", "llama.cpp Server"],
                  ["ollama", "Ollama Modelfile"],
                  ["lumo_env", "LUMO .env Config"],
                ] as Array<[DeployTarget, string]>
              ).map(([t, lbl]) => (
                <button
                  key={t}
                  type="button"
                  onClick={() => setDeployTarget(t)}
                  style={{
                    padding: "5px 10px",
                    borderRadius: 8,
                    fontSize: 12,
                    fontWeight: 600,
                    cursor: "pointer",
                    background: deployTarget === t ? "#F97316" : "rgba(255,255,255,0.06)",
                    color: deployTarget === t ? "#0B1120" : "#CBD5E1",
                    border: "1px solid rgba(255,255,255,0.12)",
                  }}
                >
                  {lbl}
                </button>
              ))}
            </div>
            <div style={{ display: "flex", gap: 6 }}>
              <button
                type="button"
                onClick={copyDeploy}
                style={{
                  background: "rgba(249, 115, 22, 0.16)",
                  border: "1px solid rgba(249, 115, 22, 0.35)",
                  color: "#FDBA74",
                  borderRadius: 8,
                  padding: "5px 10px",
                  fontSize: 12,
                  fontWeight: 600,
                  cursor: "pointer",
                }}
              >
                Copy Config
              </button>
              <button
                type="button"
                onClick={downloadDeploy}
                style={{
                  background: "rgba(255,255,255,0.07)",
                  border: "1px solid rgba(255,255,255,0.14)",
                  color: "#E2E8F0",
                  borderRadius: 8,
                  padding: "5px 10px",
                  fontSize: 12,
                  cursor: "pointer",
                }}
              >
                ⬇ {deployFilename}
              </button>
            </div>
          </div>

          <pre
            style={{
              background: "#020617",
              border: "1px solid rgba(255,255,255,0.1)",
              borderRadius: 12,
              padding: 12,
              fontSize: 12,
              color: "#A7F3D0",
              overflowX: "auto",
              maxHeight: 280,
            }}
          >
            {deployCode}
          </pre>
        </div>
      )}

      {/* TAB 3: SELF-HOSTED GPU WORKER NODES */}
      {activeTab === "nodes" && (
        <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
          <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
            <input
              type="text"
              value={nodeName}
              onChange={(e) => setNodeName(e.target.value)}
              placeholder="Node Name (e.g. RunPod A100 Primary)"
              style={{ flex: 1, minWidth: 150, background: "#111827", border: "1px solid rgba(255,255,255,0.14)", borderRadius: 8, padding: "7px 10px", color: "#F8FAFC", fontSize: 12.5 }}
            />
            <input
              type="url"
              value={nodeUrl}
              onChange={(e) => setNodeUrl(e.target.value)}
              placeholder="http://gpu-host:8000/v1"
              style={{ flex: 2, minWidth: 190, background: "#111827", border: "1px solid rgba(255,255,255,0.14)", borderRadius: 8, padding: "7px 10px", color: "#F8FAFC", fontSize: 12.5 }}
            />
            <select
              value={nodeEngine}
              onChange={(e) => setNodeEngine(e.target.value as any)}
              style={{ background: "#111827", border: "1px solid rgba(255,255,255,0.14)", borderRadius: 8, padding: "7px 10px", color: "#F8FAFC", fontSize: 12.5 }}
            >
              <option value="vllm">vLLM</option>
              <option value="llamacpp">llama.cpp</option>
              <option value="ollama">Ollama</option>
            </select>
            <input
              type="text"
              value={nodeGpu}
              onChange={(e) => setNodeGpu(e.target.value)}
              placeholder="GPU Label"
              style={{ width: 130, background: "#111827", border: "1px solid rgba(255,255,255,0.14)", borderRadius: 8, padding: "7px 10px", color: "#F8FAFC", fontSize: 12.5 }}
            />
            <button
              type="button"
              disabled={busy === "add_node"}
              onClick={addNode}
              style={{ background: "#F97316", color: "#0B1120", border: "none", borderRadius: 8, padding: "7px 14px", fontWeight: 700, cursor: "pointer", fontSize: 12.5 }}
            >
              {busy === "add_node" ? "Probing..." : "+ Add & Probe"}
            </button>
          </div>

          {nodes.length === 0 ? (
            <div style={{ fontSize: 12.5, color: "#94A3B8", textAlign: "center", padding: 14 }}>
              No self-hosted GPU worker nodes registered yet. Add your vLLM, llama.cpp, or Ollama endpoint above.
            </div>
          ) : (
            nodes.map((n) => (
              <div
                key={n.id}
                style={{
                  background: "rgba(255,255,255,0.03)",
                  border: "1px solid rgba(255,255,255,0.1)",
                  borderRadius: 10,
                  padding: 10,
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "center",
                  flexWrap: "wrap",
                  gap: 8,
                }}
              >
                <div>
                  <div style={{ fontWeight: 700, fontSize: 13.5 }}>
                    {n.name}{" "}
                    <span style={{ fontSize: 11, color: "#F97316" }}>
                      [{n.backend_engine.toUpperCase()} · {n.gpu_label}]
                    </span>
                  </div>
                  <div style={{ fontSize: 11.5, color: "#94A3B8" }}>
                    {n.base_url} · Status:{" "}
                    <strong style={{ color: n.status === "READY" ? "#4ADE80" : "#FCA5A5" }}>
                      {n.status}
                    </strong>
                    {n.latency_ms !== null ? " (" + n.latency_ms + "ms)" : ""}
                  </div>
                  {n.last_error && <div style={{ fontSize: 11, color: "#FCA5A5" }}>{n.last_error}</div>}
                </div>
                <div style={{ display: "flex", gap: 6 }}>
                  <button
                    type="button"
                    disabled={busy === n.id}
                    onClick={() => probeNode(n.id)}
                    style={{ background: "rgba(255,255,255,0.07)", border: "1px solid rgba(255,255,255,0.14)", color: "#E2E8F0", borderRadius: 6, padding: "4px 9px", fontSize: 11.5, cursor: "pointer" }}
                  >
                    Probe
                  </button>
                  <button
                    type="button"
                    onClick={() => removeNode(n.id)}
                    style={{ background: "rgba(239, 68, 68, 0.15)", border: "1px solid rgba(239, 68, 68, 0.3)", color: "#FCA5A5", borderRadius: 6, padding: "4px 9px", fontSize: 11.5, cursor: "pointer" }}
                  >
                    Remove
                  </button>
                </div>
              </div>
            ))
          )}
        </div>
      )}
    </div>
  );
};
