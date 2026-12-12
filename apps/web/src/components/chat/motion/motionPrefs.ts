"use client";

import { useEffect, useState } from "react";

const REDUCED_MOTION_STORAGE_KEY = "lumo_pref_reduced_motion";

export function readStoredReducedMotion(): boolean {
  if (typeof window === "undefined") return false;
  try {
    return window.localStorage.getItem(REDUCED_MOTION_STORAGE_KEY) === "true";
  } catch {
    return false;
  }
}

export function writeStoredReducedMotion(enabled: boolean): void {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.setItem(REDUCED_MOTION_STORAGE_KEY, enabled ? "true" : "false");
    document.documentElement.dataset.reducedMotion = enabled ? "true" : "false";
  } catch {
    // ignore storage quota failures
  }
}

/**
 * Combines OS `prefers-reduced-motion: reduce` with LUMO's user preference `reduced_motion`.
 * When true: zero loops, 80ms opacity fades only.
 */
export function useReducedMotion(explicitUserPref?: boolean): boolean {
  const [osReduced, setOsReduced] = useState(false);
  const [storedPref, setStoredPref] = useState(false);

  useEffect(() => {
    setStoredPref(readStoredReducedMotion());
    if (typeof window === "undefined" || typeof window.matchMedia !== "function") return;
    const mq = window.matchMedia("(prefers-reduced-motion: reduce)");
    const sync = () => setOsReduced(mq.matches);
    sync();
    mq.addEventListener?.("change", sync);
    return () => mq.removeEventListener?.("change", sync);
  }, []);

  const effective = Boolean(explicitUserPref || storedPref || osReduced);

  useEffect(() => {
    if (typeof document !== "undefined") {
      document.documentElement.dataset.reducedMotion = effective ? "true" : "false";
    }
  }, [effective]);

  return effective;
}
