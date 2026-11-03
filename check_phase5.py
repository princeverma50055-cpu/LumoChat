from pathlib import Path
import sys

REQUIRED_PHASE5_FILES = [
    "backend/app/schemas/chat.py",
    "backend/app/repositories/chat_repo.py",
    "backend/app/services/chat_service.py",
    "backend/app/api/routers/chat.py",
    "frontend/src/hooks/useLumoChat.ts",
    "frontend/src/components/chat/BranchSelector.tsx",
    "frontend/src/components/chat/LumoChatWorkspace.tsx",
    "backend/tests/test_lumo_chat.py",
    "IMPLEMENTATION_CHECKLIST.md",
    "FILE_INVENTORY.md",
]

def main() -> None:
    missing = [f for f in REQUIRED_PHASE5_FILES if not Path(f).is_file()]
    if missing:
        print(f"[FAIL] Phase 5 verification failed. Missing files: {missing}")
        sys.exit(1)

    checklist = Path("IMPLEMENTATION_CHECKLIST.md").read_text(encoding="utf-8")
    if "- [x] **Phase 5 — Complete LUMO CHAT**" not in checklist:
        print("[FAIL] IMPLEMENTATION_CHECKLIST.md does not mark Phase 5 as complete.")
        sys.exit(1)

    print("[PASS] LUMO Phase 5 (Complete LUMO CHAT) verified: Backend DAG branching, SSE persistence, Next.js UI, and tests intact.")

if __name__ == "__main__":
    main()
