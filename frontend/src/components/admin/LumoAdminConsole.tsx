"use client";

import React, { useState, useEffect, useCallback } from "react";
import { lumoFetch } from "@lumo/api-client";

interface OperationsSummary {
  total_tenants: number;
  total_users: number;
  active_users: number;
  total_conversations: number;
  total_messages: number;
  total_tokens_processed: number;
  total_documents_indexed: number;
  total_active_api_keys: number;
  active_paid_subscriptions: number;
  total_revenue_inr_paise: number;
  enabled_model_providers: number;
  registered_ai_models: number;
  database_status: "healthy" | "degraded";
}

interface AdminUserItem {
  id: string;
  email: string;
  role: "user" | "admin" | "owner";
  is_active: boolean;
  is_verified: boolean;
  created_at: string;
}

interface AdminProviderItem {
  id: string;
  name: string;
  provider_type: string;
  base_url: string;
  is_enabled: boolean;
}

interface AdminAIModelItem {
  id: string;
  slug: string;
  display_name: string;
  context_window: number;
  supports_vision: boolean;
  supports_tools: boolean;
  is_default: boolean;
}

interface AdminAuditLogItem {
  id: string;
  user_id: string | null;
  action: string;
  resource_type: string;
  resource_id: string | null;
  metadata_json: Record<string, unknown>;
  ip_address: string | null;
  created_at: string;
}

export const LumoAdminConsole: React.FC = () => {
  const [activeTab, setActiveTab] = useState<"users" | "ai" | "models" | "audit">("users");
  const [summary, setSummary] = useState<OperationsSummary | null>(null);
  const [users, setUsers] = useState<AdminUserItem[]>([]);
  const [providers, setProviders] = useState<AdminProviderItem[]>([]);
  const [models, setModels] = useState<AdminAIModelItem[]>([]);
  const [auditLogs, setAuditLogs] = useState<AdminAuditLogItem[]>([]);
  const [actionFilter, setActionFilter] = useState("");
  const [statusMessage, setStatusMessage] = useState<string | null>(null);

  const loadConsoleData = useCallback(async () => {
    const [telRes, usrRes, prvRes, modRes, audRes] = await Promise.all([
      lumoFetch("/api/v1/admin/telemetry"),
      lumoFetch("/api/v1/admin/users"),
      lumoFetch("/api/v1/admin/providers"),
      lumoFetch("/api/v1/admin/models"),
      lumoFetch(
        `/api/v1/admin/audit-logs${
          actionFilter ? `?action=${encodeURIComponent(actionFilter)}` : ""
        }`
      ),
    ]);

    if (telRes.ok) setSummary(await telRes.json());
    if (usrRes.ok) setUsers(await usrRes.json());
    if (prvRes.ok) setProviders(await prvRes.json());
    if (modRes.ok) setModels(await modRes.json());
    if (audRes.ok) setAuditLogs(await audRes.json());
  }, [actionFilter]);

  useEffect(() => {
    void loadConsoleData();
  }, [loadConsoleData]);

  const handleModerateUser = async (
    userId: string,
    updates: { is_active?: boolean; role?: "user" | "admin" | "owner"; revoke_all_sessions?: boolean }
  ) => {
    setStatusMessage(null);
    const res = await lumoFetch(`/api/v1/admin/users/${userId}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(updates),
    });

    if (res.ok) {
      setStatusMessage("User moderation applied and recorded in immutable audit trail.");
      await loadConsoleData();
    } else {
      const err = await res.json();
      setStatusMessage(`Error: ${err.detail || "Moderation failed"}`);
    }
  };

  const handleToggleProvider = async (provider: AdminProviderItem) => {
    const res = await lumoFetch(`/api/v1/admin/providers/${provider.id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ is_enabled: !provider.is_enabled }),
    });
    if (res.ok) {
      setStatusMessage(`Provider '${provider.name}' status updated.`);
      await loadConsoleData();
    }
  };

  const handleSetDefaultModel = async (slug: string) => {
    const res = await lumoFetch(`/api/v1/admin/models/${slug}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ is_default: true }),
    });
    if (res.ok) {
      setStatusMessage(`Default runtime model updated to '${slug}'.`);
      await loadConsoleData();
    }
  };

  return (
    <div className="min-h-screen bg-zinc-950 p-8 text-zinc-100">
      <div className="mx-auto max-w-7xl space-y-8">
        <header className="flex items-center justify-between border-b border-zinc-800 pb-4">
          <div>
            <h1 className="text-lg font-semibold text-white">
              LUMO Admin &amp; Operations Console
            </h1>
            <p className="text-xs text-zinc-400">
              Tenant Governance, Self-Hosted AI Runtime Control &amp; Immutable Audit Explorer
            </p>
          </div>
          {summary && (
            <span className="rounded-full bg-emerald-950 px-3 py-1 text-xs font-medium text-emerald-400">
              DB: {summary.database_status.toUpperCase()} &middot; {summary.enabled_model_providers} AI Providers Online
            </span>
          )}
        </header>

        {summary && (
          <section className="grid grid-cols-2 gap-4 md:grid-cols-5">
            <div className="rounded-xl border border-zinc-800 bg-zinc-900/40 p-4">
              <div className="text-xs text-zinc-400">Active / Total Users</div>
              <div className="mt-1 font-mono text-xl font-bold text-white">
                {summary.active_users} / {summary.total_users}
              </div>
            </div>
            <div className="rounded-xl border border-zinc-800 bg-zinc-900/40 p-4">
              <div className="text-xs text-zinc-400">Tokens Processed</div>
              <div className="mt-1 font-mono text-xl font-bold text-indigo-400">
                {summary.total_tokens_processed.toLocaleString()}
              </div>
            </div>
            <div className="rounded-xl border border-zinc-800 bg-zinc-900/40 p-4">
              <div className="text-xs text-zinc-400">Indexed RAG Docs</div>
              <div className="mt-1 font-mono text-xl font-bold text-white">
                {summary.total_documents_indexed}
              </div>
            </div>
            <div className="rounded-xl border border-zinc-800 bg-zinc-900/40 p-4">
              <div className="text-xs text-zinc-400">Active API Keys</div>
              <div className="mt-1 font-mono text-xl font-bold text-white">
                {summary.total_active_api_keys}
              </div>
            </div>
            <div className="rounded-xl border border-zinc-800 bg-zinc-900/40 p-4">
              <div className="text-xs text-zinc-400">Total Revenue (INR)</div>
              <div className="mt-1 font-mono text-xl font-bold text-emerald-400">
                ₹{(summary.total_revenue_inr_paise / 100).toLocaleString("en-IN")}
              </div>
            </div>
          </section>
        )}

        {statusMessage && (
          <div className="rounded-xl border border-indigo-800 bg-indigo-950/30 px-4 py-2.5 text-xs text-indigo-300">
            {statusMessage}
          </div>
        )}

        <div className="flex gap-2 border-b border-zinc-800 pb-3">
          <button
            type="button"
            onClick={() => setActiveTab("users")}
            className={`rounded-lg px-4 py-1.5 text-xs font-medium ${
              activeTab === "users" ? "bg-indigo-600 text-white" : "bg-zinc-900 text-zinc-400"
            }`}
          >
            User Moderation ({users.length})
          </button>
          <button
            type="button"
            onClick={() => setActiveTab("ai")}
            className={`rounded-lg px-4 py-1.5 text-xs font-medium ${
              activeTab === "ai" ? "bg-indigo-600 text-white" : "bg-zinc-900 text-zinc-400"
            }`}
          >
            AI Engine Providers ({providers.length})
          </button>
          <button
            type="button"
            onClick={() => setActiveTab("models")}
            className={`rounded-lg px-4 py-1.5 text-xs font-medium ${
              activeTab === "models" ? "bg-indigo-600 text-white" : "bg-zinc-900 text-zinc-400"
            }`}
          >
            AI Models ({models.length})
          </button>
          <button
            type="button"
            onClick={() => setActiveTab("audit")}
            className={`rounded-lg px-4 py-1.5 text-xs font-medium ${
              activeTab === "audit" ? "bg-indigo-600 text-white" : "bg-zinc-900 text-zinc-400"
            }`}
          >
            Immutable Audit Logs ({auditLogs.length})
          </button>
        </div>

        {activeTab === "users" && (
          <section className="rounded-xl border border-zinc-800 bg-zinc-900/30 p-6">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-zinc-800 text-zinc-400">
                <tr>
                  <th className="py-2">Email</th>
                  <th className="py-2">RBAC Role</th>
                  <th className="py-2">Status</th>
                  <th className="py-2 text-right">Moderation Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-zinc-800/70">
                {users.map((u) => (
                  <tr key={u.id}>
                    <td className="py-3 font-medium text-zinc-200">{u.email}</td>
                    <td className="py-3">
                      <select
                        value={u.role}
                        onChange={(e) =>
                          void handleModerateUser(u.id, {
                            role: e.target.value as "user" | "admin" | "owner",
                          })
                        }
                        className="rounded border border-zinc-800 bg-zinc-950 px-2 py-1 text-xs text-zinc-200"
                      >
                        <option value="user">user</option>
                        <option value="admin">admin</option>
                        <option value="owner">owner</option>
                      </select>
                    </td>
                    <td className="py-3">
                      <span
                        className={`rounded-full px-2 py-0.5 text-[11px] ${
                          u.is_active
                            ? "bg-emerald-950 text-emerald-400"
                            : "bg-red-950 text-red-400"
                        }`}
                      >
                        {u.is_active ? "Active" : "Suspended"}
                      </span>
                    </td>
                    <td className="space-x-3 py-3 text-right">
                      <button
                        type="button"
                        onClick={() =>
                          void handleModerateUser(u.id, {
                            is_active: !u.is_active,
                            revoke_all_sessions: u.is_active,
                          })
                        }
                        className="text-amber-400 hover:underline"
                      >
                        {u.is_active ? "Suspend & Revoke" : "Reactivate"}
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </section>
        )}

        {activeTab === "ai" && (
          <section className="space-y-3 rounded-xl border border-zinc-800 bg-zinc-900/30 p-6">
            {providers.map((prv) => (
              <div
                key={prv.id}
                className="flex items-center justify-between rounded-xl border border-zinc-800 bg-zinc-950 p-4"
              >
                <div>
                  <div className="text-sm font-semibold text-white">{prv.name}</div>
                  <div className="font-mono text-xs text-zinc-400">
                    Type: {prv.provider_type} &middot; Endpoint: {prv.base_url}
                  </div>
                </div>
                <button
                  type="button"
                  onClick={() => void handleToggleProvider(prv)}
                  className={`rounded-xl px-4 py-2 text-xs font-semibold ${
                    prv.is_enabled
                      ? "bg-emerald-600 text-white"
                      : "bg-zinc-800 text-zinc-400"
                  }`}
                >
                  {prv.is_enabled ? "Enabled (Click to Disable)" : "Disabled (Click to Enable)"}
                </button>
              </div>
            ))}
          </section>
        )}

        {activeTab === "models" && (
          <section className="space-y-3 rounded-xl border border-zinc-800 bg-zinc-900/30 p-6">
            {models.map((m) => (
              <div
                key={m.id}
                className="flex items-center justify-between rounded-xl border border-zinc-800 bg-zinc-950 p-4"
              >
                <div>
                  <div className="text-sm font-semibold text-white">
                    {m.display_name} (<code>{m.slug}</code>)
                  </div>
                  <div className="font-mono text-xs text-zinc-400">
                    Context: {m.context_window} tok &middot; Vision: {String(m.supports_vision)} &middot; Tools: {String(m.supports_tools)}
                  </div>
                </div>
                <button
                  type="button"
                  disabled={m.is_default}
                  onClick={() => void handleSetDefaultModel(m.slug)}
                  className={`rounded-xl px-4 py-2 text-xs font-semibold ${
                    m.is_default
                      ? "bg-indigo-600 text-white"
                      : "bg-zinc-800 text-zinc-300 hover:bg-zinc-700"
                  }`}
                >
                  {m.is_default ? "Default Model" : "Set Default"}
                </button>
              </div>
            ))}
          </section>
        )}

        {activeTab === "audit" && (
          <section className="space-y-4 rounded-xl border border-zinc-800 bg-zinc-900/30 p-6">
            <div className="flex gap-3">
              <input
                type="text"
                value={actionFilter}
                onChange={(e) => setActionFilter(e.target.value)}
                placeholder="Filter by action (e.g. admin.user.moderate)..."
                className="flex-1 rounded-xl border border-zinc-800 bg-zinc-950 px-3 py-2 text-xs text-white"
              />
            </div>

            <div className="space-y-2">
              {auditLogs.map((log) => (
                <div
                  key={log.id}
                  className="rounded-lg border border-zinc-800 bg-zinc-950 p-3 text-xs"
                >
                  <div className="flex items-center justify-between text-zinc-400">
                    <span className="font-mono font-semibold text-indigo-400">{log.action}</span>
                    <span>
                      {log.ip_address || "internal"} &middot;{" "}
                      {new Date(log.created_at).toLocaleString()}
                    </span>
                  </div>
                  <div className="mt-1 font-mono text-[11px] text-zinc-300">
                    Resource: {log.resource_type} ({log.resource_id || "N/A"}) &middot; Metadata:{" "}
                    {JSON.stringify(log.metadata_json)}
                  </div>
                </div>
              ))}
            </div>
          </section>
        )}
      </div>
    </div>
  );
};
