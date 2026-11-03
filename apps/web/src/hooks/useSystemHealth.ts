"use client";

import { useCallback, useEffect, useState } from "react";
import { LUMO_MODULES, type PlatformHealthSummary, type SubsystemHealthReport } from "@lumo/types";

const API_BASE_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

function buildHonestOfflineSummary(): PlatformHealthSummary {
  const nowIso = new Date().toISOString();
  const subsystems = {} as PlatformHealthSummary["subsystems"];

  for (const mod of LUMO_MODULES) {
    subsystems[mod.id] = {
      subsystem: mod.name,
      status: mod.defaultStatusWhenOffline,
      message: `${mod.name} backend or self-hosted model server is not currently connected (${API_BASE_URL}).`,
      checkedAtIso: nowIso,
      latencyMs: null,
    };
  }

  subsystems.billing = {
    subsystem: "Razorpay Billing Engine",
    status: "PAYMENT PROVIDER NOT CONFIGURED",
    message: "Razorpay merchant credentials have not been configured in the active environment.",
    checkedAtIso: nowIso,
    latencyMs: null,
  };

  subsystems.database = {
    subsystem: "PostgreSQL + pgvector",
    status: "AI SERVICE UNAVAILABLE",
    message: "Core FastAPI service (/api/v1/health) is unreachable.",
    checkedAtIso: nowIso,
    latencyMs: null,
  };

  return {
    apiReachable: false,
    overallStatus: "MODEL NOT CONFIGURED",
    activeModelId: null,
    inferenceBackend: "unconfigured",
    subsystems,
  };
}

export function useSystemHealth() {
  const [health, setHealth] = useState<PlatformHealthSummary>(() => buildHonestOfflineSummary());
  const [isChecking, setIsChecking] = useState<boolean>(true);

  const checkHealth = useCallback(async () => {
    setIsChecking(true);
    const startMs = performance.now();
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 3500);

    try {
      const response = await fetch(`${API_BASE_URL}/api/v1/health`, {
        method: "GET",
        headers: { Accept: "application/json" },
        signal: controller.signal,
        cache: "no-store",
      });
      clearTimeout(timeoutId);

      if (!response.ok) {
        setHealth(buildHonestOfflineSummary());
        return;
      }

      const data = (await response.json()) as Partial<PlatformHealthSummary>;
      const latency = Math.round(performance.now() - startMs);
      const fallback = buildHonestOfflineSummary();

      setHealth({
        apiReachable: true,
        overallStatus: data.overallStatus ?? "MODEL NOT CONFIGURED",
        activeModelId: data.activeModelId ?? null,
        inferenceBackend: data.inferenceBackend ?? "unconfigured",
        subsystems: data.subsystems ?? {
          ...fallback.subsystems,
          database: {
            subsystem: "PostgreSQL + pgvector",
            status: "OPERATIONAL",
            message: `Connected via FastAPI (${latency}ms).`,
            checkedAtIso: new Date().toISOString(),
            latencyMs: latency,
          } satisfies SubsystemHealthReport,
        },
      });
    } catch {
      clearTimeout(timeoutId);
      setHealth(buildHonestOfflineSummary());
    } finally {
      setIsChecking(false);
    }
  }, []);

  useEffect(() => {
    void checkHealth();
  }, [checkHealth]);

  return { health, isChecking, refreshHealth: checkHealth };
}
