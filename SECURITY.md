# LUMO Security Policy & Verified Controls

Every control listed below is implemented in `backend/app/` and covered by automated tests in `backend/tests/`:

1. **Authentication (`backend/app/services/auth_service.py`, `test_auth_real.py`):**
   - Passwords hashed with Argon2id (`argon2-cffi`).
   - Account lockout after 5 failed login attempts in 15 minutes.
   - HttpOnly session cookies with DB-backed revocation.
   - Production startup fails fast if `JWT_SECRET_KEY` or `CSRF_SECRET_KEY` is missing or shorter than 32 characters.
2. **CSRF & CORS (`backend/app/security/csrf.py`, `backend/app/main.py`):**
   - Fail-closed HMAC-SHA256 `X-CSRF-Token` validation required on all cookie-authenticated unsafe HTTP methods (`POST`, `PUT`, `PATCH`, `DELETE`).
   - Explicit `CORS_ALLOWED_ORIGINS` allowlist only (no wildcard regex with credentials).
3. **SSRF Protection (`backend/app/net/safe_fetch.py`, `test_phase1_security.py`):**
   - Resolves DNS and rejects all non-global IPs (loopback, RFC1918, link-local, metadata `169.254.169.254`, IPv4-mapped IPv6).
   - Re-validates every redirect hop (max 3) and caps streamed response size.
4. **Code Sandbox Isolation (`backend/app/code/sandbox.py`, `test_phase1_security.py`):**
   - Host subprocess execution is completely removed.
   - Disabled by default (`CODE_SANDBOX_ENABLED=false` → `SANDBOX_NOT_CONFIGURED`).
5. **Payment Integrity (`backend/app/services/billing_service.py`, `test_phase1_security.py`):**
   - No default Razorpay secrets.
   - Orders are persisted server-side (`payment_orders`), verified against Razorpay's API, and protected against replay attacks.
6. **Prompt-Injection Defense (`backend/app/ai/prompt_builder.py`, `test_phase1_security.py`):**
   - Client history roles are restricted to `user` and `assistant`.
   - Retrieved RAG/web context is isolated inside `<untrusted_context>` delimiters and model control tokens are stripped.
