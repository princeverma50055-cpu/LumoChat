export class ApiError extends Error {
  status: number;
  code: string;
  retryAfterSec?: number;

  constructor(message: string, status: number, code = "API_ERROR", retryAfterSec?: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.retryAfterSec = retryAfterSec;
  }
}

let inMemoryCsrfToken: string | null = null;

export function setCsrfToken(token: string | null): void {
  inMemoryCsrfToken = token;
}

export function getCsrfToken(): string | null {
  return inMemoryCsrfToken;
}

export function getApiBaseUrl(): string {
  const configured = (process.env.NEXT_PUBLIC_API_URL || "").trim().replace(/\/+$/, "");
  if (configured) return configured;
  if (process.env.NODE_ENV === "production") {
    throw new Error("NEXT_PUBLIC_API_URL is required in production builds.");
  }
  return "http://localhost:8000";
}

export async function refreshCsrfToken(): Promise<string | null> {
  try {
    const res = await fetch(getApiBaseUrl() + "/api/v1/auth/me", {
      method: "GET",
      credentials: "include",
      headers: { Accept: "application/json" },
    });
    if (!res.ok) return null;
    const data = await res.json();
    if (typeof data?.csrf_token === "string") {
      inMemoryCsrfToken = data.csrf_token;
      return inMemoryCsrfToken;
    }
    return null;
  } catch {
    return null;
  }
}

export async function apiFetch<T = unknown>(
  path: string,
  init: RequestInit = {}
): Promise<T> {
  const url = path.startsWith("http") ? path : getApiBaseUrl() + path;
  const method = (init.method || "GET").toUpperCase();
  const headers = new Headers(init.headers || {});

  if (!headers.has("Accept")) {
    headers.set("Accept", "application/json");
  }
  if (init.body && !(init.body instanceof FormData) && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }

  // Attach CSRF header for all state-mutating requests
  if (!["GET", "HEAD", "OPTIONS"].includes(method)) {
    if (!inMemoryCsrfToken) {
      await refreshCsrfToken();
    }
    if (inMemoryCsrfToken) {
      headers.set("X-CSRF-Token", inMemoryCsrfToken);
    }
  }

  const res = await fetch(url, {
    ...init,
    method,
    headers,
    credentials: "include",
  });

  if (res.status === 402) {
    const body = await res.json().catch(() => ({}));
    throw new ApiError(
      body?.detail || "Monthly token quota exceeded. Please upgrade your plan.",
      402,
      "QUOTA_EXCEEDED"
    );
  }

  if (res.status === 429) {
    const retryAfter = Number(res.headers.get("Retry-After") || "30");
    const body = await res.json().catch(() => ({}));
    throw new ApiError(
      body?.detail || "Too many requests. Please wait before retrying.",
      429,
      "RATE_LIMITED",
      Number.isFinite(retryAfter) ? retryAfter : 30
    );
  }

  if (res.status === 503) {
    const body = await res.json().catch(() => ({}));
    throw new ApiError(
      body?.detail || "MODEL_NOT_CONFIGURED — Self-hosted AI model is not available.",
      503,
      "MODEL_NOT_CONFIGURED"
    );
  }

  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new ApiError(
      body?.detail || "Request failed with HTTP " + res.status,
      res.status,
      "HTTP_" + res.status
    );
  }

  if (res.status === 204) {
    return undefined as T;
  }

  const data = (await res.json()) as T;
  if (data && typeof data === "object" && "csrf_token" in data) {
    const token = (data as Record<string, unknown>).csrf_token;
    if (typeof token === "string") setCsrfToken(token);
  }
  return data;
}
