"use client";

import React, {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
} from "react";
import { LumoApiClient } from "@lumo/api-client";
import type {
  AuthSessionResult,
  LoginPayload,
  LumoUser,
  RegisterPayload,
} from "@lumo/types";

const API_URL = process.env.NEXT_PUBLIC_API_URL || "https://lumochat.onrender.com";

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

export const AuthProvider: React.FC<{ children: React.ReactNode }> = ({
  children,
}) => {
  const apiClient = useMemo(() => new LumoApiClient(API_URL), []);
  const [user, setUser] = useState<LumoUser | null>(null);
  const [isLoading, setIsLoading] = useState<boolean>(true);

  const refreshUser = useCallback(async () => {
    setIsLoading(true);
    try {
      const session = await apiClient.getCurrentSession();
      setUser(session.user);
    } catch {
      setUser(null);
    } finally {
      setIsLoading(false);
    }
  }, [apiClient]);

  useEffect(() => {
    void refreshUser();
  }, [refreshUser]);

  const login = useCallback(
    async (payload: LoginPayload): Promise<AuthSessionResult> => {
      const res = await apiClient.login(payload);
      setUser(res.user);
      return res;
    },
    [apiClient]
  );

  const register = useCallback(
    async (payload: RegisterPayload): Promise<AuthSessionResult> => {
      const res = await apiClient.register(payload);
      setUser(res.user);
      return res;
    },
    [apiClient]
  );

  const logout = useCallback(async () => {
    try {
      await apiClient.logout();
    } finally {
      setUser(null);
    }
  }, [apiClient]);

  return (
    <AuthContext.Provider
      value={{
        user,
        isLoading,
        apiClient,
        login,
        register,
        logout,
        refreshUser,
        setUserDirect: setUser,
      }}
    >
      {children}
    </AuthContext.Provider>
  );
};

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) {
    throw new Error("useAuth must be used inside an AuthProvider");
  }
  return ctx;
}
