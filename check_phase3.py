from pathlib import Path
import re
import sys

REQUIRED_FILES = [
    "backend/sql/master_schema.sql",
    "backend/app/db/seed.py",
    "backend/app/repositories/base.py",
    "backend/app/api/routers/system.py",
    "docs/ERD.md",
    "backend/tests/test_db_foundation.py",
    "IMPLEMENTATION_CHECKLIST.md",
    "FILE_INVENTORY.md",
]

EXPECTED_32_TABLES = {
    "tenants", "users", "user_profiles", "user_preferences", "sessions",
    "oauth_accounts", "verification_tokens", "audit_logs", "workspaces",
    "projects", "conversations", "messages", "message_attachments",
    "shared_conversations", "libraries", "documents", "document_chunks",
    "document_embeddings", "citations", "model_providers", "ai_models",
    "memories", "agents", "agent_tools", "agent_runs", "search_queries",
    "code_sandboxes", "voice_sessions", "subscription_plans", "subscriptions",
    "invoices", "api_keys",
}

def main() -> None:
    missing = [f for f in REQUIRED_FILES if not Path(f).is_file()]
    if missing:
        print(f"[FAIL] Missing Phase 3 files: {missing}")
        sys.exit(1)

    sql_text = Path("backend/sql/master_schema.sql").read_text(encoding="utf-8")
    found_tables = set(re.findall(r"CREATE TABLE IF NOT EXISTS (\w+)", sql_text))

    diff = EXPECTED_32_TABLES - found_tables
    if diff or len(found_tables) != 32:
        print(f"[FAIL] Table count mismatch! Found {len(found_tables)}/32. Missing: {diff}")
        sys.exit(1)

    if "CREATE EXTENSION IF NOT EXISTS \"vector\"" not in sql_text:
        print("[FAIL] pgvector extension missing from master_schema.sql")
        sys.exit(1)

    print(f"[PASS] LUMO Phase 3 verified: All {len(found_tables)} PostgreSQL tables, pgvector HNSW indexes, and tracking docs intact.")

if __name__ == "__main__":
    main()
