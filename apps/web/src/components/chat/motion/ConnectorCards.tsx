"use client";

import React, { memo, useEffect, useState } from "react";

export interface ConnectorStatusItem {
  id: string;
  name: string;
  icon: string;
  phase: number;
  status: "CONNECTED" | "NOT_CONNECTED" | "NOT_CONFIGURED";
  detail: string;
}

export interface ConnectorActionProposal {
  proposal_id: string;
  conversation_id: string;
  connector_id: string;
  action_name: string;
  title: string;
  summary: string;
  payload: Record<string, unknown>;
  status: "pending" | "executed" | "failed" | "cancelled";
  result?: Record<string, unknown>;
}

/**
 * Compact "Connect" row rendered inside the Composer '+' menu.
 * Shows honest CONNECTED / NOT_CONNECTED / NOT_CONFIGURED state with inline encrypted connect.
 */
export const ConnectorConnectRow: React.FC<{ visible: boolean }> = memo(({ visible }) => {
  const [items, setItems] = useState<ConnectorStatusItem[]>([]);
  const [selected, setSelected] = useState<ConnectorStatusItem | null>(null);
  const [tokenInput, setTokenInput] = useState("");
  const [labelInput, setLabelInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);

  const load = async () => {
    try {
      const res = await fetch("/api/lumo/connectors", { cache: "no-store" });
      if (!res.ok) return;
      const data = await res.json();
      if (Array.isArray(data?.connectors)) setItems(data.connectors);
    } catch {
      // ignore transient offline
    }
  };

  useEffect(() => {
    if (visible) void load();
  }, [visible]);

  if (!visible) return null;

  const handleConnect = async () => {
    if (!selected || !tokenInput.trim()) return;
    setBusy(true);
    setMsg(null);
    try {
      const res = await fetch("/api/lumo/connectors?action=connect", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          connector_id: selected.id,
          access_token: tokenInput.trim(),
          account_label: labelInput.trim() || selected.name,
        }),
      });
      if (res.ok) {
        setTokenInput("");
        setLabelInput("");
        setSelected(null);
        setMsg(`${selected.name} connected (encrypted at rest).`);
        await load();
      } else {
        setMsg("Could not save connector token.");
      }
    } finally {
      setBusy(false);
    }
  };

  const handleDisconnect = async (cid: string) => {
    setBusy(true);
    try {
      await fetch(`/api/lumo/connectors?id=${encodeURIComponent(cid)}`, { method: "DELETE" });
      setSelected(null);
      await load();
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="lumo-connector-strip lumo-plus-menu-spring" aria-label="Connect external tools">
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 6 }}>
        <span style={{ fontSize: 11, fontWeight: 700, letterSpacing: "0.04em", color: "#93c5fd", textTransform: "uppercase" }}>
          Connect
        </span>
        {msg ? <span style={{ fontSize: 11, color: "#a7f3d0" }}>{msg}</span> : null}
      </div>

      <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
        {items.slice(0, 8).map((c) => (
          <button
            key={c.id}
            type="button"
            className="lumo-connector-chip"
            data-conn-status={c.status}
            onClick={() => {
              setSelected((cur) => (cur?.id === c.id ? null : c));
              setMsg(null);
            }}
            title={c.detail}
          >
            <span>{c.icon}</span>
            <span>{c.name}</span>
            <span className="lumo-conn-dot" />
          </button>
        ))}
      </div>

      {selected ? (
        <div className="lumo-connector-card-inline">
          <div style={{ display: "flex", justifyContent: "space-between", gap: 8, marginBottom: 4 }}>
            <strong style={{ fontSize: 12, color: "#f8fafc" }}>
              {selected.icon} {selected.name} — {selected.status.replace("_", " ")}
            </strong>
            <button
              type="button"
              onClick={() => setSelected(null)}
              style={{ background: "transparent", border: "none", color: "#94a3b8", cursor: "pointer", fontSize: 12 }}
            >
              ✕
            </button>
          </div>
          <div style={{ fontSize: 11.5, color: "#cbd5e1", marginBottom: 8 }}>{selected.detail}</div>

          {selected.status === "CONNECTED" && selected.id !== "web" ? (
            <button
              type="button"
              disabled={busy}
              onClick={() => void handleDisconnect(selected.id)}
              className="lumo-btn-cancel"
            >
              Disconnect
            </button>
          ) : selected.id !== "web" ? (
            <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
              <input
                type="password"
                value={tokenInput}
                onChange={(e) => setTokenInput(e.target.value)}
                placeholder={`Paste ${selected.name} token (encrypted at rest)`}
                style={{
                  flex: "1 1 180px",
                  padding: "5px 8px",
                  borderRadius: 8,
                  border: "1px solid rgba(148,163,184,0.3)",
                  background: "rgba(2,6,23,0.7)",
                  color: "#f8fafc",
                  fontSize: 12,
                }}
              />
              <button
                type="button"
                disabled={busy || !tokenInput.trim()}
                onClick={() => void handleConnect()}
                className="lumo-btn-confirm"
              >
                Connect
              </button>
            </div>
          ) : null}
        </div>
      ) : null}
    </div>
  );
});

ConnectorConnectRow.displayName = "ConnectorConnectRow";

export interface ConnectorConfirmCardsProps {
  proposals: ConnectorActionProposal[];
  onUpdated: (proposal: ConnectorActionProposal) => void;
}

/**
 * In-chat Confirm / Cancel action cards.
 * Zero side effects occur until the user taps Confirm. Persists across page refresh.
 */
export const ConnectorConfirmCards: React.FC<ConnectorConfirmCardsProps> = memo(
  ({ proposals, onUpdated }) => {
    const [busyId, setBusyId] = useState<string | null>(null);

    if (!proposals || proposals.length === 0) return null;

    const act = async (proposalId: string, decision: "confirm" | "cancel") => {
      setBusyId(proposalId);
      try {
        const res = await fetch(
          `/api/lumo/connectors?action=${decision}&proposal_id=${encodeURIComponent(proposalId)}`,
          { method: "POST" }
        );
        const data = await res.json().catch(() => ({}));
        if (data?.proposal) onUpdated(data.proposal as ConnectorActionProposal);
      } finally {
        setBusyId(null);
      }
    };

    return (
      <div style={{ display: "flex", flexDirection: "column", gap: 8, marginTop: 8 }}>
        {proposals.map((p) => {
          const isPending = p.status === "pending";
          const resDetail =
            p.result && typeof p.result.detail === "string" ? p.result.detail : null;

          return (
            <div key={p.proposal_id} className="lumo-confirm-card">
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                <strong style={{ fontSize: 12.5, color: "#f8fafc" }}>🔌 {p.title}</strong>
                <span className="lumo-confirm-status" data-act-status={p.status}>
                  {p.status}
                </span>
              </div>

              <div style={{ fontSize: 12, color: "#cbd5e1", marginTop: 4 }}>{p.summary}</div>

              {p.payload && Object.keys(p.payload).length > 0 ? (
                <pre
                  style={{
                    margin: "7px 0 0",
                    padding: "6px 8px",
                    borderRadius: 8,
                    background: "rgba(2, 6, 23, 0.58)",
                    color: "#bfdbfe",
                    fontSize: 11,
                    overflowX: "auto",
                    whiteSpace: "pre-wrap",
                  }}
                >
                  {JSON.stringify(p.payload, null, 2)}
                </pre>
              ) : null}

              {resDetail ? (
                <div style={{ marginTop: 6, fontSize: 11.5, color: p.status === "executed" ? "#a7f3d0" : "#fde68a" }}>
                  {resDetail}
                </div>
              ) : null}

              {isPending ? (
                <div style={{ display: "flex", gap: 8, marginTop: 9 }}>
                  <button
                    type="button"
                    disabled={busyId === p.proposal_id}
                    onClick={() => void act(p.proposal_id, "confirm")}
                    className="lumo-btn-confirm"
                  >
                    {busyId === p.proposal_id ? "Running..." : "Confirm"}
                  </button>
                  <button
                    type="button"
                    disabled={busyId === p.proposal_id}
                    onClick={() => void act(p.proposal_id, "cancel")}
                    className="lumo-btn-cancel"
                  >
                    Cancel
                  </button>
                </div>
              ) : null}
            </div>
          );
        })}
      </div>
    );
  }
);

ConnectorConfirmCards.displayName = "ConnectorConfirmCards";
