"use client";

import React, {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
} from "react";
import type { ThemeMode } from "@lumo/types";

export const THEME_STORAGE_KEY = "lumo_theme_preference";
const LEGACY_THEME_KEY = "lumo_theme_pref";

export type ResolvedTheme = "dark" | "light";

interface ThemeContextValue {
  theme: ThemeMode;
  resolvedTheme: ResolvedTheme;
  isHydrated: boolean;
  setTheme: (mode: ThemeMode) => void;
  toggleTheme: () => void;
  cycleTheme: () => void;
}

const ThemeContext = createContext<ThemeContextValue | undefined>(undefined);

function isValidThemeMode(value: string | null): value is ThemeMode {
  return value === "light" || value === "dark" || value === "system";
}

function getSystemTheme(): ResolvedTheme {
  if (typeof window === "undefined" || typeof window.matchMedia !== "function") {
    return "light";
  }
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

function resolveEffectiveTheme(mode: ThemeMode): ResolvedTheme {
  return mode === "system" ? getSystemTheme() : mode;
}

export const ThemeProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [theme, setThemeState] = useState<ThemeMode>("system");
  const [resolvedTheme, setResolvedTheme] = useState<ResolvedTheme>("light");
  const [isHydrated, setIsHydrated] = useState(false);

  const applyThemeToDom = useCallback((mode: ThemeMode, withTransition = false) => {
    if (typeof window === "undefined" || typeof document === "undefined") {
      return;
    }

    const root = document.documentElement;
    const effective = resolveEffectiveTheme(mode);

    if (withTransition) {
      root.classList.add("lumo-theme-transition");
      window.setTimeout(() => {
        root.classList.remove("lumo-theme-transition");
      }, 260);
    }

    root.setAttribute("data-theme", effective);
    root.setAttribute("data-lumo-theme", effective);
    root.style.colorScheme = effective;

    if (effective === "dark") {
      root.classList.add("dark");
      root.classList.remove("light");
    } else {
      root.classList.add("light");
      root.classList.remove("dark");
    }

    // Update browser meta theme-color dynamically for mobile/PWA chrome
    const metaThemeColor = document.querySelector('meta[name="theme-color"]');
    if (metaThemeColor) {
      metaThemeColor.setAttribute("content", effective === "dark" ? "#0B1120" : "#2563EB");
    }

    setResolvedTheme(effective);
  }, []);

  // Initial hydration from localStorage (fallback to "system")
  useEffect(() => {
    if (typeof window === "undefined") return;

    const savedPrimary = window.localStorage.getItem(THEME_STORAGE_KEY);
    const savedLegacy = window.localStorage.getItem(LEGACY_THEME_KEY);
    const initialMode: ThemeMode = isValidThemeMode(savedPrimary)
      ? savedPrimary
      : isValidThemeMode(savedLegacy)
      ? savedLegacy
      : "system";

    setThemeState(initialMode);
    applyThemeToDom(initialMode, false);
    setIsHydrated(true);
  }, [applyThemeToDom]);

  // Live OS color-scheme listener when mode is "system"
  useEffect(() => {
    if (typeof window === "undefined" || typeof window.matchMedia !== "function") return;
    if (theme !== "system") return;

    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    const handleSystemChange = () => {
      applyThemeToDom("system", true);
    };

    mq.addEventListener("change", handleSystemChange);
    return () => mq.removeEventListener("change", handleSystemChange);
  }, [theme, applyThemeToDom]);

  // Cross-tab localStorage sync
  useEffect(() => {
    if (typeof window === "undefined") return;

    const handleStorage = (event: StorageEvent) => {
      if (event.key !== THEME_STORAGE_KEY && event.key !== LEGACY_THEME_KEY) return;
      if (isValidThemeMode(event.newValue)) {
        setThemeState(event.newValue);
        applyThemeToDom(event.newValue, true);
      }
    };

    window.addEventListener("storage", handleStorage);
    return () => window.removeEventListener("storage", handleStorage);
  }, [applyThemeToDom]);

  const setTheme = useCallback(
    (mode: ThemeMode) => {
      setThemeState(mode);
      if (typeof window !== "undefined") {
        try {
          window.localStorage.setItem(THEME_STORAGE_KEY, mode);
          window.localStorage.setItem(LEGACY_THEME_KEY, mode);
        } catch {
          // Ignore storage quota / private-mode restrictions
        }
      }
      applyThemeToDom(mode, true);
    },
    [applyThemeToDom]
  );

  const toggleTheme = useCallback(() => {
    const next: ThemeMode = resolvedTheme === "dark" ? "light" : "dark";
    setTheme(next);
  }, [resolvedTheme, setTheme]);

  const cycleTheme = useCallback(() => {
    const order: ThemeMode[] = ["light", "dark", "system"];
    const next = order[(order.indexOf(theme) + 1) % order.length];
    setTheme(next);
  }, [theme, setTheme]);

  const value = useMemo<ThemeContextValue>(
    () => ({
      theme,
      resolvedTheme,
      isHydrated,
      setTheme,
      toggleTheme,
      cycleTheme,
    }),
    [theme, resolvedTheme, isHydrated, setTheme, toggleTheme, cycleTheme]
  );

  return <ThemeContext.Provider value={value}>{children}</ThemeContext.Provider>;
};

export function useTheme(): ThemeContextValue {
  const ctx = useContext(ThemeContext);
  if (!ctx) {
    throw new Error("useTheme must be used inside a ThemeProvider");
  }
  return ctx;
}
