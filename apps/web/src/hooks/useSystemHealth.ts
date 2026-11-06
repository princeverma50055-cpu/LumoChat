"use client";
import { useCallback, useEffect, useState } from "react";
import { LUMO_MODULES, type PlatformHealthSummary } from "@lumo/types";

const API_BASE_URL = (process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000").replace(/\/+$/, "");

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

export function useSystemHealth() {
  const [health, setHealth] = useState<PlatformHealthSummary>(() =>
    buildUnreachableSummary("Checking LUMO Core API status...")
  );
  const [isChecking, setIsChecking] = useState<boolean>(true);

  const checkHealth = useCallback(async () => {
    setIsChecking(true);
    const t0 = typeof performance !== "undefined" ? performance.now() : Date.now();
    try {
      const response = await fetch(`${API_BASE_URL}/api/v1/health`, {
        method: "GET",
        headers: { Accept: "application/json" },
        cache: "no-store",
      });
      const latency = Math.round((typeof performance !== "undefined" ? performance.now() : Date.now()) - t0);
      if (!response.ok) {
        setHealth(buildUnreachableSummary(`UNREACHABLE: Backend returned HTTP ${response.status}`));
        return;
      }
      const data = await response.json();
      const nowIso = new Date().toISOString();
      const dbOk = data.database === "connected";
      const infBackend = data.inference_backend || "unconfigured";
      const modelOk = infBackend !== "unconfigured" && data.inference_status !== "MODEL NOT CONFIGURED";
      const rzpOk = data.billing_status === "OPERATIONAL";

      const subsystems = {} as PlatformHealthSummary["subsystems"];
      for (const mod of LUMO_MODULES) {
        subsystems[mod.id] = {
          subsystem: mod.name,
          status: modelOk ? "OPERATIONAL" : "MODEL NOT CONFIGURED",
          message: modelOk ? `Connected via ${infBackend}` : "MODEL NOT CONFIGURED",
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

      setHealth({
        apiReachable: true,
        overallStatus: dbOk && modelOk ? "OPERATIONAL" : "DEGRADED",
        activeModelId: data.default_model || null,
        inferenceBackend: infBackend as any,
        subsystems,
      });
    } catch (err: any) {
      setHealth(
        buildUnreachableSummary(
          `UNREACHABLE: Cannot connect to LUMO API at ${API_BASE_URL} (${err?.message || "Network error"}).`
        )
      );
    } finally {
      setIsChecking(false);
    }
  }, []);

  useEffect(() => {
    void checkHealth();
  }, [checkHealth]);

  return { health, isChecking, refreshHealth: checkHealth };
}
