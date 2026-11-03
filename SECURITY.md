# LUMO Security Policy & Architecture

**Owner:** Prince Verma | ProjectX Hub (`https://projectxhub.in`)

## 1. Non-Negotiable Security Rules

1. **Zero Plain-Text Credentials:** User passwords are hashed exclusively with **Argon2id** (`time_cost=3`, `memory_cost=65536`, `parallelism=4`).
2. **Cryptographic API Keys:** Developer API keys (`lumo_live_<random>`, `lumo_test_<random>`) are generated using 32 bytes of CSPRNG entropy (`secrets.token_urlsafe`), displayed once at creation, and stored only as HMAC-SHA256 hashes salted with `API_KEY_HMAC_PEPPER`.
3. **Strict Tenant & User Isolation:** Every database query against `conversations`, `messages`, `attachments`, `memories`, `documents`, `api_keys`, and `subscriptions` enforces a mandatory `WHERE user_id = :authenticated_user_id` predicate at the repository layer.
4. **Prohibited External AI SDKs:** No third-party hosted inference API keys or SDKs are permitted in the runtime environment. `scripts/setup/validate_env.py` enforces this rule automatically in CI and prior to startup.
5. **Server-Side Payment Verification:** Subscriptions are never activated by frontend redirects. Activation requires cryptographic HMAC-SHA256 verification of Razorpay server signatures and idempotent `payment_events` recording.
6. **Isolated Code Execution:** LUMO Code executes untrusted snippets exclusively inside ephemeral, rootless Docker containers with `--network none`, read-only root filesystems, strict memory caps (`128MB`), and CPU quotas.
7. **Frontend Secret Isolation:** No `NEXT_PUBLIC_*` variable may ever hold a secret key, database URI, internal inference URL, or payment secret.

## 2. Vulnerability Reporting

Security issues discovered during internal QA or external audits must be reported directly to the Founder & Owner (Prince Verma) via ProjectX Hub (`https://projectxhub.in`) and logged in the internal security audit tracker before public disclosure.
