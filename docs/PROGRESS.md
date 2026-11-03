# Project Build Tracker

## Phase 1: Project Scaffolding & Configuration [COMPLETED]
- [x] Directory structure, dependencies, `.env` validation, Docker setup

## Phase 2: Core Infrastructure & Logging [COMPLETED]
- [x] Structured JSON logging, exception handlers, correlation ID middleware

## Phase 3: Database Foundation & Multi-Tenant Isolation [COMPLETED]
- [x] **Batch 1**: Async SQLAlchemy engine, session factory, Base declarative models, Alembic setup
- [x] **Batch 2**: Tenant repositories, idempotent seeders, `/system/health` router, master SQL schema, ERD, `check_phase3.py`

## Phase 4: Authentication, RBAC & Tenant Context Middleware [COMPLETED]
- [x] **Batch 1**:
  - [x] `app/core/security/passwords.py` (Bcrypt hashing & verification)
  - [x] `app/core/security/jwt.py` (Tenant-aware access & refresh JWT issuer/verifier)
  - [x] `app/schemas/auth.py` (Pydantic v2 Auth contracts)
  - [x] `app/api/dependencies/auth.py` (Tenant context & `require_roles` RBAC dependencies)
- [x] **Batch 2**:
  - [x] `app/core/middleware/tenant.py` (`TenantContextMiddleware` & `contextvars` binding)
  - [x] `app/api/routers/auth.py` (`/auth/login`, `/auth/refresh`, `/auth/me`, `/auth/admin-only`)
  - [x] `tests/test_auth_rbac.py` & `check_phase4.py`

## Phase 5: Core Domain Services, Audit Logging & Rate Limiting [NEXT]
- [ ] Batch 1: Domain schemas, service layer with automatic audit log emission, Redis/in-memory tenant rate limiter
- [ ] Batch 2: Domain CRUD routers, integration tests, `check_phase5.py`, updated tracking docs
