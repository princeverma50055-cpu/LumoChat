"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { LUMO_MODULES, type PlatformHealthSummary } from "@lumo/types";

const API_BASE_URL = (process.env.NEXT_PUBLIC_API_URL || "").replace(/\/+$/, "");
const HEALTH_TIMEOUT_MS = 5000;
const AUTO_POLL_INTERVAL_MS = 60_000;

function buildUnreachableSummary(reason: string): PlatformHealthSummary {
  const nowIso = new Date().toISOString();
  const subsystems = {} as PlatformHealthSummary["subsystems"];

  for (const mod of LUMO_MODULES) {
    subsystems[mod.id] = {
      subsystem: mod.name,
      status: "STORAGE SERVICE UNAVAILABLE",
      message: reason,
      checkedAtIso: nowIso,
      latencyMs: null,
    };
  }

  subsystems.billing = {
    subsystem: "Razorpay Billing Engine",
    status: "MODEL NOT CONFIGURED",
    message: "PAYMENT PROVIDER NOT CONFIGURED",
    checkedAtIso: nowIso,
    latencyMs: null,
  };

  subsystems.database = {
    subsystem: "PostgreSQL + pgvector",
    status: "STORAGE SERVICE UNAVAILABLE",
    message: reason,
    checkedAtIso: nowIso,
    latencyMs: null,
  };

  return {
    apiReachable: false,
    overallStatus: "AI SERVICE UNAVAILABLE",
    activeModelId: null,
    inferenceBackend: "unconfigured",
    subsystems,
  };
}

async function fetchWithTimeout(url: string, signal: AbortSignal): Promise<Response> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), HEALTH_TIMEOUT_MS);

  const onParentAbort = () => controller.abort();
  signal.addEventListener("abort", onParentAbort, { once: true });

  try {
    return await fetch(url, {
      method: "GET",
      headers: { Accept: "application/json" },
      cache: "no-store",
      signal: controller.signal,
    });
  } finally {
    clearTimeout(timer);
    signal.removeEventListener("abort", onParentAbort);
  }
}

export function useSystemHealth(pollIntervalMs: number = AUTO_POLL_INTERVAL_MS) {
  const [health, setHealth] = useState<PlatformHealthSummary>(() =>
    buildUnreachableSummary("Checking LUMO Core API status...")
  );
  const [isChecking, setIsChecking] = useState<boolean>(true);
  const [lastCheckedAt, setLastCheckedAt] = useState<string | null>(null);
  const [gatewayMode, setGatewayMode] = useState<"core-api" | "next-gateway" | "offline">("offline");

  const abortRef = useRef<AbortController | null>(null);
  const isMountedRef = useRef<boolean>(true);

  const checkHealth = useCallback(async () => {
    abortRef.current?.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;

    if (isMountedRef.current) setIsChecking(true);
    const t0 = typeof performance !== "undefined" ? performance.now() : Date.now();

    // 1. Primary Probe: FastAPI Core Backend (if NEXT_PUBLIC_API_URL is configured)
    if (API_BASE_URL) {
      try {
        const response = await fetchWithTimeout(API_BASE_URL + "/api/v1/health", ctrl.signal);
        const latency = Math.round(
          (typeof performance !== "undefined" ? performance.now() : Date.now()) - t0
        );

        if (response.ok) {
          const data = await response.json();
          const nowIso = new Date().toISOString();
          const dbOk = data.database === "connected";
          const infBackend = data.inference_backend || "unconfigured";
          const modelOk =
            infBackend !== "unconfigured" && data.inference_status !== "MODEL NOT CONFIGURED";
          const rzpOk = data.billing_status === "OPERATIONAL";

          const subsystems = {} as PlatformHealthSummary["subsystems"];
          for (const mod of LUMO_MODULES) {
            subsystems[mod.id] = {
              subsystem: mod.name,
              status: modelOk ? "OPERATIONAL" : "MODEL NOT CONFIGURED",
              message: modelOk ? "Connected via " + infBackend : "MODEL NOT CONFIGURED",
              checkedAtIso: nowIso,
              latencyMs: latency,
            };
          }
          subsystems.billing = {
            subsystem: "Razorpay Billing Engine",
            status: rzpOk ? "OPERATIONAL" : "MODEL NOT CONFIGURED",
            message: rzpOk ? "Razorpay configured" : "PAYMENT PROVIDER NOT CONFIGURED",
            checkedAtIso: nowIso,
            latencyMs: latency,
          };
          subsystems.database = {
            subsystem: "PostgreSQL + pgvector",
            status: dbOk ? "OPERATIONAL" : "STORAGE SERVICE UNAVAILABLE",
            message: dbOk ? "PostgreSQL connected" : "Database unreachable",
            checkedAtIso: nowIso,
            latencyMs: latency,
          };

          if (isMountedRef.current) {
            setHealth({
              apiReachable: true,
              overallStatus: dbOk && modelOk ? "OPERATIONAL" : "DEGRADED",
              activeModelId: data.default_model || null,
              inferenceBackend: infBackend as PlatformHealthSummary["inferenceBackend"],
              subsystems,
            });
            setGatewayMode("core-api");
            setLastCheckedAt(nowIso);
            setIsChecking(false);
          }
          return;
        }
      } catch {
        // Fall through to Next.js /api/lumo gateway probe
      }
    }

    // 2. Fallback Probe: Built-in Next.js /api/lumo Gateway (Vercel / Unified Web Deployment)
    try {
      const gwRes = await fetchWithTimeout("/api/lumo", ctrl.signal);
      const latency = Math.round(
        (typeof performance !== "undefined" ? performance.now() : Date.now()) - t0
      );

      if (gwRes.ok) {
        const data = await gwRes.json();
        const nowIso = new Date().toISOString();
        const selfHostedReady = Boolean(data?.self_hosted_configured);
        const subsystems = {} as PlatformHealthSummary["subsystems"];

        for (const mod of LUMO_MODULES) {
          subsystems[mod.id] = {
            subsystem: mod.name,
            status: selfHostedReady ? "OPERATIONAL" : "MODEL NOT CONFIGURED",
            message: selfHostedReady
              ? "Self-hosted inference connected"
              : "Local gateway active (connect LUMO_INFERENCE_BASE_URL for full LLM)",
            checkedAtIso: nowIso,
            latencyMs: latency,
          };
        }

        subsystems.billing = {
          subsystem: "Razorpay Billing Engine",
          status: "MODEL NOT CONFIGURED",
          message: "PAYMENT PROVIDER NOT CONFIGURED",
          checkedAtIso: nowIso,
          latencyMs: latency,
        };

        subsystems.database = {
          subsystem: "PostgreSQL + pgvector",
          status: "STORAGE SERVICE UNAVAILABLE",
          message: "Core FastAPI database not connected",
          checkedAtIso: nowIso,
          latencyMs: latency,
        };

        if (isMountedRef.current) {
          setHealth({
            apiReachable: true,
            overallStatus: selfHostedReady ? "OPERATIONAL" : "DEGRADED",
            activeModelId: data?.models?.[1]?.id || "lumo-pro",
            inferenceBackend: (selfHostedReady
              ? "llama_cpp"
              : "unconfigured") as PlatformHealthSummary["inferenceBackend"],
            subsystems,
          });
          setGatewayMode("next-gateway");
          setLastCheckedAt(nowIso);
          setIsChecking(false);
        }
        return;
      }

      if (isMountedRef.current) {
        setHealth(
          buildUnreachableSummary("UNREACHABLE: Gateway returned HTTP " + gwRes.status)
        );
        setGatewayMode("offline");
      }
    } catch (err: unknown) {
      if ((err as Error)?.name === "AbortError") return;
      const msg = err instanceof Error ? err.message : "Network error";
      if (isMountedRef.current) {
        setHealth(
          buildUnreachableSummary(
            "UNREACHABLE: Cannot connect to LUMO API (" + msg + ")."
          )
        );
        setGatewayMode("offline");
      }
    } finally {
      if (isMountedRef.current) {
        setIsChecking(false);
      }
    }
  }, []);

  useEffect(() => {
    isMountedRef.current = true;
    void checkHealth();

    const onOnline = () => void checkHealth();
    window.addEventListener("online", onOnline);

    const intervalId =
      pollIntervalMs > 0
        ? setInterval(() => {
            if (typeof document === "undefined" || document.visibilityState === "visible") {
              void checkHealth();
            }
          }, pollIntervalMs)
        : null;

    return () => {
      isMountedRef.current = false;
      abortRef.current?.abort();
      window.removeEventListener("online", onOnline);
      if (intervalId) clearInterval(intervalId);
    };
  }, [checkHealth, pollIntervalMs]);

  return {
    health,
    isChecking,
    lastCheckedAt,
    gatewayMode,
    refreshHealth: checkHealth,
  };
}
