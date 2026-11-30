"use client";

import React, { useCallback, useEffect, useState } from "react";

interface McpToolItem {
  server_id: string;
  name: string;
  qualified_name: string;
  description: string;
  input_schema: Record<string, unknown>;
}

interface McpServerItem {
  id: string;
  name: string;
  transport: string;
  endpoint_url: string;
  description: string;
  enabled: boolean;
  has_auth: boolean;
  status: string;
  last_error: string | null;
  tool_count: number;
  tools: McpToolItem[];
}

interface McpAuditItem {
  id: string;
  timestamp: string;
  server_id: string;
  tool_name: string;
  status: string;
  latency_ms: number;
  output_preview: string;
  error: string | null;
}

export interface McpHubPanelProps {
  onClose?: () => void;
  onToast?: (msg: string) => void;
}

export const McpHubPanel: React.FC<McpHubPanelProps> = ({ onClose, onToast }) => {
  const [servers, setServers] = useState<McpServerItem[]>([]);
  const [audit, setAudit] = useState<McpAuditItem[]>([]);
  const [name, setName] = useState("");
  const [endpointUrl, setEndpointUrl] = useState("https://");
  const [authHeader, setAuthHeader] = useState("");
  const [selectedServerId, setSelectedServerId] = useState("lumo-github");
  const [selectedToolName, setSelectedToolName] = useState("get_repo");
  const [argsJson, setArgsJson] = useState('{"owner": "princeverma50055-cpu", "repo": "LumoChat"}');
  const [toolResult, setToolResult] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const loadHub = useCallback(async () => {
    try {
      const res = await fetch("/api/lumo/mcp", { method: "GET" });
      const data = await res.json().catch(() => ({}));
      if (res.ok) {
        setServers(Array.isArray(data.servers) ? data.servers : []);
        setAudit(Array.isArray(data.audit) ? data.audit : []);
        setErrorMsg(null);
      } else {
        setErrorMsg(data?.detail || "Failed to load MCP Hub.");
      }
    } catch (err) {
      setErrorMsg((err as Error)?.message || "MCP Hub unreachable.");
    }
  }, []);

  useEffect(() => {
    loadHub();
  }, [loadHub]);

  const addServer = async () => {
    if (name.trim().length < 2 || !endpointUrl.startsWith("http")) return;
    setBusy("add");
    setErrorMsg(null);
    try {
      const res = await fetch("/api/lumo/mcp", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          action: "register",
          name: name.trim(),
          endpoint_url: endpointUrl.trim(),
          auth_header: authHeader.trim() || null,
        }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        setErrorMsg(data?.detail || "Could not register MCP server.");
      } else {
        setName("");
        setEndpointUrl("https://");
        setAuthHeader("");
        await loadHub();
        if (onToast) onToast("MCP Server registered & synced!");
      }
    } finally {
      setBusy(null);
    }
  };

  const syncServer = async (serverId: string) => {
    setBusy(serverId);
    try {
      await fetch("/api/lumo/mcp", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action: "sync", server_id: serverId }),
      });
      await loadHub();
    } finally {
      setBusy(null);
    }
  };

  const removeServer = async (serverId: string) => {
    setBusy(serverId);
    try {
      await fetch("/api/lumo/mcp?server_id=" + encodeURIComponent(serverId), {
        method: "DELETE",
      });
      await loadHub();
    } finally {
      setBusy(null);
    }
  };

  const runTool = async () => {
    setBusy("call");
    setErrorMsg(null);
    setToolResult(null);
    let parsedArgs: Record<string, unknown> = {};
    try {
      parsedArgs = JSON.parse(argsJson || "{}");
    } catch {
      setErrorMsg("Invalid JSON in tool arguments.");
      setBusy(null);
      return;
    }

    try {
      const res = await fetch("/api/lumo/mcp", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          action: "call",
          server_id: selectedServerId,
          tool_name: selectedToolName,
          arguments: parsedArgs,
        }),
      });
      const data = await res.json().catch(() => ({}));
      setToolResult(JSON.stringify(data, null, 2));
      await loadHub();
    } finally {
      setBusy(null);
    }
  };

  return (
    <div
      style={{
        background: "#0B1120",
        border: "1px solid rgba(249, 115, 22, 0.35)",
        borderRadius: 16,
        padding: 16,
        color: "#F8FAFC",
        display: "flex",
        flexDirection: "column",
        gap: 14,
      }}
    >
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
        <div>
          <div style={{ fontWeight: 700, fontSize: 16, color: "#F97316" }}>
            LUMO MCP (Model Context Protocol) Hub
          </div>
          <div style={{ fontSize: 12, color: "#94A3B8" }}>
            Plug-and-play JSON-RPC 2.0 connectors for GitHub, SQL, REST APIs & external MCP servers
          </div>
        </div>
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
              cursor: "pointer",
              fontSize: 12,
            }}
          >
            Close
          </button>
        )}
      </div>

      {/* Register Remote MCP Server */}
      <div
        style={{
          background: "rgba(255,255,255,0.03)",
          border: "1px solid rgba(255,255,255,0.08)",
          borderRadius: 12,
          padding: 12,
          display: "flex",
          flexDirection: "column",
          gap: 8,
        }}
      >
        <div style={{ fontSize: 12, fontWeight: 700, color: "#94A3B8" }}>CONNECT REMOTE MCP SERVER</div>
        <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
          <input
            type="text"
            value={name}
            onChange={(e) => setName(e.target.value)}
            placeholder="Server Name (e.g. Notion MCP)"
            style={{
              flex: 1,
              minWidth: 160,
              background: "#111827",
              border: "1px solid rgba(255,255,255,0.14)",
              borderRadius: 8,
              padding: "8px 10px",
              color: "#F8FAFC",
              fontSize: 13,
            }}
          />
          <input
            type="url"
            value={endpointUrl}
            onChange={(e) => setEndpointUrl(e.target.value)}
            placeholder="https://mcp.example.com/rpc"
            style={{
              flex: 2,
              minWidth: 200,
              background: "#111827",
              border: "1px solid rgba(255,255,255,0.14)",
              borderRadius: 8,
              padding: "8px 10px",
              color: "#F8FAFC",
              fontSize: 13,
            }}
          />
          <input
            type="password"
            value={authHeader}
            onChange={(e) => setAuthHeader(e.target.value)}
            placeholder="Optional Authorization header"
            style={{
              flex: 1,
              minWidth: 160,
              background: "#111827",
              border: "1px solid rgba(255,255,255,0.14)",
              borderRadius: 8,
              padding: "8px 10px",
              color: "#F8FAFC",
              fontSize: 13,
            }}
          />
          <button
            type="button"
            disabled={busy === "add"}
            onClick={addServer}
            style={{
              background: "#F97316",
              color: "#0B1120",
              border: "none",
              borderRadius: 8,
              padding: "8px 14px",
              fontWeight: 700,
              cursor: "pointer",
              fontSize: 13,
            }}
          >
            {busy === "add" ? "Connecting..." : "+ Connect"}
          </button>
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

      {/* Connected Servers Grid */}
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(230px, 1fr))",
          gap: 10,
        }}
      >
        {servers.map((srv) => (
          <div
            key={srv.id}
            style={{
              background: "rgba(255,255,255,0.03)",
              border: "1px solid rgba(255,255,255,0.1)",
              borderRadius: 12,
              padding: 12,
              display: "flex",
              flexDirection: "column",
              gap: 6,
            }}
          >
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <span style={{ fontSize: 11, fontWeight: 700, color: "#F97316" }}>
                {srv.transport.toUpperCase()}
              </span>
              <span
                style={{
                  fontSize: 11,
                  fontWeight: 600,
                  color: srv.status === "READY" ? "#22C55E" : "#FCA5A5",
                }}
              >
                {srv.status} ({srv.tool_count} tools)
              </span>
            </div>
            <div style={{ fontSize: 13.5, fontWeight: 700 }}>{srv.name}</div>
            <div style={{ fontSize: 11.5, color: "#94A3B8" }}>{srv.description}</div>
            <div style={{ display: "flex", gap: 6, flexWrap: "wrap", marginTop: 4 }}>
              {srv.tools.map((t) => (
                <button
                  key={t.qualified_name}
                  type="button"
                  onClick={() => {
                    setSelectedServerId(srv.id);
                    setSelectedToolName(t.name);
                  }}
                  style={{
                    background: "rgba(249, 115, 22, 0.14)",
                    border: "1px solid rgba(249, 115, 22, 0.3)",
                    color: "#FDBA74",
                    borderRadius: 6,
                    padding: "2px 7px",
                    fontSize: 11,
                    cursor: "pointer",
                  }}
                >
                  {t.name}
                </button>
              ))}
            </div>
            {srv.transport !== "builtin" && (
              <div style={{ display: "flex", gap: 6, marginTop: 4 }}>
                <button
                  type="button"
                  onClick={() => syncServer(srv.id)}
                  style={{
                    background: "rgba(255,255,255,0.07)",
                    border: "1px solid rgba(255,255,255,0.12)",
                    color: "#E2E8F0",
                    borderRadius: 6,
                    padding: "4px 8px",
                    fontSize: 11,
                    cursor: "pointer",
                  }}
                >
                  Sync
                </button>
                <button
                  type="button"
                  onClick={() => removeServer(srv.id)}
                  style={{
                    background: "rgba(239, 68, 68, 0.15)",
                    border: "1px solid rgba(239, 68, 68, 0.3)",
                    color: "#FCA5A5",
                    borderRadius: 6,
                    padding: "4px 8px",
                    fontSize: 11,
                    cursor: "pointer",
                  }}
                >
                  Remove
                </button>
              </div>
            )}
          </div>
        ))}
      </div>

      {/* Live Tool Runner */}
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
        <div style={{ fontSize: 12, fontWeight: 700, color: "#94A3B8" }}>
          INTERACTIVE MCP TOOL RUNNER ({selectedServerId} → {selectedToolName})
        </div>
        <textarea
          rows={3}
          value={argsJson}
          onChange={(e) => setArgsJson(e.target.value)}
          style={{
            background: "#111827",
            border: "1px solid rgba(255,255,255,0.14)",
            borderRadius: 8,
            padding: 10,
            color: "#F8FAFC",
            fontFamily: "monospace",
            fontSize: 12.5,
          }}
        />
        <button
          type="button"
          disabled={busy === "call"}
          onClick={runTool}
          style={{
            alignSelf: "flex-start",
            background: "#F97316",
            color: "#0B1120",
            border: "none",
            borderRadius: 8,
            padding: "8px 14px",
            fontWeight: 700,
            cursor: "pointer",
            fontSize: 13,
          }}
        >
          {busy === "call" ? "Executing..." : "Run Tool"}
        </button>

        {toolResult && (
          <pre
            style={{
              background: "#020617",
              border: "1px solid rgba(255,255,255,0.08)",
              borderRadius: 8,
              padding: 10,
              fontSize: 12,
              overflowX: "auto",
              maxHeight: 240,
              color: "#A7F3D0",
            }}
          >
            {toolResult}
          </pre>
        )}
      </div>

      {audit.length > 0 && (
        <div style={{ fontSize: 11.5, color: "#94A3B8" }}>
          Recent Executions: {audit.slice(0, 3).map((a) => a.server_id + "." + a.tool_name + " (" + a.status + ", " + a.latency_ms + "ms)").join(" · ")}
        </div>
      )}
    </div>
  );
};
