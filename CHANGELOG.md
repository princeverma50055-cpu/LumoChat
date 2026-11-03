# Changelog — LUMO Platform

All notable changes to the LUMO platform are documented in this file.

## [0.1.0-phase0] — 2026-11-01
### Added
- Initialized `lumo-platform` monorepo architecture for ProjectX Hub (Founder & Owner: Prince Verma).
- Created master `.env.example` with explicit separation of core settings, self-hosted AI inference endpoints, SearXNG search, Whisper/Piper voice, Razorpay billing, and security secrets.
- Implemented `scripts/setup/validate_env.py` with zero-external-AI enforcement and honest subsystem readiness reporting.
- Implemented `scripts/health/check_foundation.py` automated acceptance test suite for Phase 0.
- Created `docker-compose.yml` and `infra/docker/postgres/init-db.sql` for local PostgreSQL 16 (`pgvector`), Redis 7, and SearXNG orchestration.
- Established governance documentation (`ARCHITECTURE.md`, `DECISIONS.md`, `PROJECT_STATUS.md`, `FILE_INVENTORY.md`, `IMPLEMENTATION_CHECKLIST.md`, `SECURITY.md`, `CONTRIBUTING.md`).
- Added `.github/workflows/ci.yml` continuous integration pipeline.
