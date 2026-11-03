"use client";

import React, { createContext, useCallback, useContext, useEffect, useState } from "react";
import type { ThemeMode } from "@lumo/types";

const STORAGE_KEY = "lumo_theme_preference";

interface ThemeContextValue {
  theme: ThemeMode;
  resolvedTheme: "dark" | "light";
  setTheme: (mode: ThemeMode) => void;
  toggleTheme: () => void;
}

const ThemeContext = createContext<ThemeContextValue | undefined>(undefined);

export const ThemeProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [theme, setThemeState] = useState<ThemeMode>("dark");
  const [resolvedTheme, setResolvedTheme] = useState<"dark" | "light">("dark");

  const applyThemeToDom = useCallback((mode: ThemeMode) => {
    if (typeof window === "undefined") {
      return;
    }
    const prefersLight =
      typeof window.matchMedia === "function" &&
      window.matchMedia("(prefers-color-scheme: light)").matches;

    const effective: "dark" | "light" =
      mode === "system" ? (prefersLight ? "light" : "dark") : mode;

    document.documentElement.setAttribute("data-theme", effective);
    setResolvedTheme(effective);
  }, []);

  useEffect(() => {
    const saved = window.localStorage.getItem(STORAGE_KEY) as ThemeMode | null;
    const initialMode: ThemeMode =
      saved === "dark" || saved === "light" || saved === "system" ? saved : "dark";
    setThemeState(initialMode);
    applyThemeToDom(initialMode);
  }, [applyThemeToDom]);

  const setTheme = useCallback(
    (mode: ThemeMode) => {
      setThemeState(mode);
      if (typeof window !== "undefined") {
        window.localStorage.setItem(STORAGE_KEY, mode);
      }
      applyThemeToDom(mode);
    },
    [applyThemeToDom]
  );

  const toggleTheme = useCallback(() => {
    const next: ThemeMode = resolvedTheme === "dark" ? "light" : "dark";
    setTheme(next);
  }, [resolvedTheme, setTheme]);

  return (
    <ThemeContext.Provider value={{ theme, resolvedTheme, setTheme, toggleTheme }}>
      {children}
    </ThemeContext.Provider>
  );
};

export function useTheme(): ThemeContextValue {
  const ctx = useContext(ThemeContext);
  if (!ctx) {
    throw new Error("useTheme must be used inside a ThemeProvider");
  }
  return ctx;
}
