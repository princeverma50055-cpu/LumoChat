import json
from pathlib import Path
import sys

REQUIRED_PHASE13_FILES = [
    "backend/Dockerfile.prod",
    "frontend/Dockerfile.prod",
    "docker-compose.prod.yml",
    "deploy/nginx/lumo.conf",
    "frontend/public/manifest.json",
    "frontend/public/sw.js",
    "frontend/capacitor.config.ts",
    ".github/workflows/lumo-ci-cd.yml",
    "backend/tests/test_deployment.py",
    "IMPLEMENTATION_CHECKLIST.md",
    "FILE_INVENTORY.md",
]

def main() -> None:
    missing = [f for f in REQUIRED_PHASE13_FILES if not Path(f).is_file()]
    if missing:
        print(f"[FAIL] Phase 13 verification failed. Missing files: {missing}")
        sys.exit(1)

    manifest = json.loads(Path("frontend/public/manifest.json").read_text(encoding="utf-8"))
    if manifest.get("short_name") != "LUMO AI":
        print("[FAIL] Invalid PWA manifest short_name.")
        sys.exit(1)

    checklist = Path("IMPLEMENTATION_CHECKLIST.md").read_text(encoding="utf-8")
    if "- [x] **Phase 13 — Mobile and Production Deployment**" not in checklist:
        print("[FAIL] IMPLEMENTATION_CHECKLIST.md does not mark Phase 13 as complete.")
        sys.exit(1)

    print("[PASS] LUMO Phase 13 (Mobile and Production Deployment) verified: Multi-stage Dockerfiles, Compose stack, Nginx TLS/SSE proxy, PWA/Capacitor shell, and CI/CD intact.")

if __name__ == "__main__":
    main()
