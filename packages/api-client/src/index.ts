/**
 * LUMO Platform — Typed API Client with Session Cookie & CSRF Propagation
 * Parent Organization: ProjectX Hub (https://projectxhub.in)
 * Founder & Owner: Prince Verma
 */

import type {
  AuthSessionResult,
  LoginPayload,
  LumoUser,
  RegisterPayload,
  SessionRecord,
  UpdatePreferencesPayload,
  UpdateProfilePayload,
  UserDataExport,
} from "@lumo/types";

const DEFAULT_API_BASE_URL =
  (typeof process !== "undefined" && process.env?.NEXT_PUBLIC_API_URL) ||
  "https://lumochat.onrender.com";

let globalCsrfToken: string | null = null;

export function setGlobalCsrfToken(token: string | null): void {
  globalCsrfToken = token;
  if (typeof window !== "undefined") {
    if (token) {
      window.sessionStorage.setItem("lumo_csrf_token", token);
    } else {
      window.sessionStorage.removeItem("lumo_csrf_token");
    }
  }
}

export function getGlobalCsrfToken(): string | null {
  if (globalCsrfToken) return globalCsrfToken;
  if (typeof window !== "undefined") {
    return window.sessionStorage.getItem("lumo_csrf_token");
  }
  return null;
}

/**
 * Drop-in fetch wrapper for all LUMO Studio components that automatically:
 * 1. Resolves relative `/api/v1/*` and `/v1/*` paths against `NEXT_PUBLIC_API_URL`
 * 2. Includes HTTP-only session cookies (`credentials: "include"`)
 * 3. Attaches `X-CSRF-Token` on state-mutating methods (`POST`, `PUT`, `PATCH`, `DELETE`)
 */
export async function lumoFetch(
  pathOrUrl: string,
  init: RequestInit = {}
): Promise<Response> {
  const baseUrl = DEFAULT_API_BASE_URL.replace(/\/+$/, "");
  const targetUrl = pathOrUrl.startsWith("http")
    ? pathOrUrl
    : `${baseUrl}${pathOrUrl.startsWith("/") ? "" : "/"}${pathOrUrl}`;

  const headers = new Headers(init.headers || {});
  const csrf = getGlobalCsrfToken();
  const method = (init.method || "GET").toUpperCase();
  if (csrf && !["GET", "HEAD", "OPTIONS"].includes(method) && !headers.has("X-CSRF-Token")) {
    headers.set("X-CSRF-Token", csrf);
  }

  return fetch(targetUrl, {
    ...init,
    headers,
    credentials: init.credentials ?? "include",
  });
}

export class LumoApiError extends Error {
  public readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = "LumoApiError";
    this.status = status;
  }
}

export class LumoApiClient {
  private readonly baseUrl: string;
  private csrfToken: string | null = null;

  constructor(baseUrl?: string) {
    this.baseUrl = (baseUrl || DEFAULT_API_BASE_URL).replace(/\/+$/, "");
  }

  public setCsrfToken(token: string | null): void {
    this.csrfToken = token;
    setGlobalCsrfToken(token);
  }

  public getCsrfToken(): string | null {
    return this.csrfToken || getGlobalCsrfToken();
  }

  private async request<T>(
    path: string,
    options: RequestInit = {}
  ): Promise<T> {
    const headers = new Headers(options.headers || {});
    if (!headers.has("Content-Type") && options.body && !(options.body instanceof FormData)) {
      headers.set("Content-Type", "application/json");
    }
    headers.set("Accept", "application/json");

    const activeCsrf = this.getCsrfToken();
    if (activeCsrf) {
      headers.set("X-CSRF-Token", activeCsrf);
    }

    let response: Response;
    try {
      response = await fetch(`${this.baseUrl}${path}`, {
        ...options,
        headers,
        credentials: "include",
      });
    } catch {
      throw new LumoApiError(
        `AI SERVICE UNAVAILABLE: Cannot reach LUMO Core API at ${this.baseUrl}. Ensure backend is running.`,
        503
      );
    }

    if (!response.ok) {
      let detail = `HTTP ${response.status}`;
      try {
        const errJson = (await response.json()) as {
          detail?: string | Array<{ msg?: string }>;
        };
        if (typeof errJson.detail === "string") {
          detail = errJson.detail;
        } else if (Array.isArray(errJson.detail) && errJson.detail[0]?.msg) {
          detail = errJson.detail.map((e) => e.msg).join(" | ");
        }
      } catch {
        // Fallback to status text
      }
      throw new LumoApiError(detail, response.status);
    }

    return (await response.json()) as T;
  }

  public async register(payload: RegisterPayload): Promise<AuthSessionResult> {
    const res = await this.request<AuthSessionResult>("/api/v1/auth/register", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    this.setCsrfToken(res.csrf_token);
    return res;
  }

  public async login(payload: LoginPayload): Promise<AuthSessionResult> {
    const res = await this.request<AuthSessionResult>("/api/v1/auth/login", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    this.setCsrfToken(res.csrf_token);
    return res;
  }

  public async logout(): Promise<{ status: string }> {
    const res = await this.request<{ status: string }>("/api/v1/auth/logout", {
      method: "POST",
    });
    this.setCsrfToken(null);
    return res;
  }

  public async getCurrentSession(): Promise<AuthSessionResult> {
    const res = await this.request<AuthSessionResult>("/api/v1/auth/me", {
      method: "GET",
    });
    this.setCsrfToken(res.csrf_token);
    return res;
  }

  public async verifyEmail(token: string): Promise<LumoUser> {
    return this.request<LumoUser>("/api/v1/auth/verify-email", {
      method: "POST",
      body: JSON.stringify({ token }),
    });
  }

  public async requestPasswordReset(email: string): Promise<{
    status: string;
    email_delivery_status: string;
    reset_token_dev_only?: string | null;
  }> {
    return this.request("/api/v1/auth/password-reset/request", {
      method: "POST",
      body: JSON.stringify({ email }),
    });
  }

  public async confirmPasswordReset(
    token: string,
    newPassword: string
  ): Promise<{ status: string }> {
    return this.request("/api/v1/auth/password-reset/confirm", {
      method: "POST",
      body: JSON.stringify({ token, new_password: newPassword }),
    });
  }

  public async changePassword(
    currentPassword: string,
    newPassword: string
  ): Promise<{ status: string }> {
    return this.request("/api/v1/auth/password/change", {
      method: "POST",
      body: JSON.stringify({
        current_password: currentPassword,
        new_password: newPassword,
      }),
    });
  }

  public async updateProfile(payload: UpdateProfilePayload): Promise<LumoUser> {
    return this.request<LumoUser>("/api/v1/users/me/profile", {
      method: "PATCH",
      body: JSON.stringify(payload),
    });
  }

  public async updatePreferences(
    payload: UpdatePreferencesPayload
  ): Promise<LumoUser> {
    return this.request<LumoUser>("/api/v1/users/me/preferences", {
      method: "PATCH",
      body: JSON.stringify(payload),
    });
  }

  public async listMySessions(): Promise<SessionRecord[]> {
    return this.request<SessionRecord[]>("/api/v1/users/me/sessions", {
      method: "GET",
    });
  }

  public async revokeSession(
    sessionId: string
  ): Promise<{ status: string; session_id: string }> {
    return this.request(`/api/v1/users/me/sessions/${sessionId}`, {
      method: "DELETE",
    });
  }

  public async exportMyData(): Promise<UserDataExport> {
    return this.request<UserDataExport>("/api/v1/users/me/export", {
      method: "GET",
    });
  }

  public async deleteMyAccount(
    password: string,
    confirmationPhrase: "DELETE MY LUMO ACCOUNT"
  ): Promise<{ status: string }> {
    const res = await this.request<{ status: string }>(
      "/api/v1/users/me/delete",
      {
        method: "POST",
        body: JSON.stringify({
          password,
          confirmation_phrase: confirmationPhrase,
        }),
      }
    );
    this.setCsrfToken(null);
    return res;
  }
}
