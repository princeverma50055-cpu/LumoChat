"use client";
import React, { createContext, useCallback, useContext, useEffect, useMemo, useState } from "react";
import { LumoApiClient } from "@lumo/api-client";
import type { AuthSessionResult, LoginPayload, LumoUser, RegisterPayload } from "@lumo/types";

const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";
const STORAGE_USER_KEY = "lumo_active_user_v1";

interface AuthContextValue {
  user: LumoUser | null;
  isLoading: boolean;
  apiClient: LumoApiClient;
  login: (payload: LoginPayload) => Promise<AuthSessionResult>;
  register: (payload: RegisterPayload) => Promise<AuthSessionResult>;
  logout: () => Promise<void>;
  refreshUser: () => Promise<void>;
  setUserDirect: (user: LumoUser | null) => void;
}

const AuthContext = createContext<AuthContextValue | undefined>(undefined);

export const AuthProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const apiClient = useMemo(() => new LumoApiClient(API_URL), []);
  const [user, setUser] = useState<LumoUser | null>(null);
  const [isLoading, setIsLoading] = useState<boolean>(true);

  const persist = useCallback((u: LumoUser | null) => {
    setUser(u);
    if (typeof window !== "undefined") {
      if (u) window.localStorage.setItem(STORAGE_USER_KEY, JSON.stringify(u));
      else window.localStorage.removeItem(STORAGE_USER_KEY);
    }
  }, []);

  const refreshUser = useCallback(async () => {
    setIsLoading(true);
    try {
      const s = await apiClient.getCurrentSession();
      persist(s.user);
    } catch {
      persist(null);
    } finally {
      setIsLoading(false);
    }
  }, [apiClient, persist]);

  useEffect(() => {
    void refreshUser();
  }, [refreshUser]);

  const login = useCallback(
    async (payload: LoginPayload): Promise<AuthSessionResult> => {
      try {
        const r = await apiClient.login(payload);
        persist(r.user);
        return r;
      } catch (err) {
        persist(null);
        throw new Error(
          err instanceof Error
            ? err.message
            : "Authentication failed: Backend API or PostgreSQL database is unreachable."
        );
      }
    },
    [apiClient, persist]
  );

  const register = useCallback(
    async (payload: RegisterPayload): Promise<AuthSessionResult> => {
      try {
        const r = await apiClient.register(payload);
        persist(r.user);
        return r;
      } catch (err) {
        persist(null);
        throw new Error(
          err instanceof Error
            ? err.message
            : "Registration failed: Backend API or PostgreSQL database is unreachable."
        );
      }
    },
    [apiClient, persist]
  );

  const logout = useCallback(async () => {
    try {
      await apiClient.logout();
    } catch {
      // Clear local session state even if backend is offline
    } finally {
      persist(null);
    }
  }, [apiClient, persist]);

  return (
    <AuthContext.Provider
      value={{ user, isLoading, apiClient, login, register, logout, refreshUser, setUserDirect: persist }}
    >
      {children}
    </AuthContext.Provider>
  );
};

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error("useAuth must be used inside an AuthProvider");
  return ctx;
}
