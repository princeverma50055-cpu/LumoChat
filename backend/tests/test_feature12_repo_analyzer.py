from __future__ import annotations

import pytest

from backend.app.ai.repo_analyzer import (
    is_indexable_repo_path,
    parse_github_repo_input,
    scan_code_for_static_findings,
)


def test_parse_github_repo_input_variants() -> None:
    assert parse_github_repo_input("princeverma50055-cpu/LumoChat") == (
        "princeverma50055-cpu",
        "LumoChat",
        None,
    )
    assert parse_github_repo_input("https://github.com/owner/repo/tree/dev") == (
        "owner",
        "repo",
        "dev",
    )
    with pytest.raises(ValueError):
        parse_github_repo_input("https://evil.example.com/owner/repo")


def test_indexable_path_filter_and_static_scanner() -> None:
    assert is_indexable_repo_path("backend/app/main.py") is True
    assert is_indexable_repo_path("node_modules/react/index.js") is False
    assert is_indexable_repo_path("package-lock.json") is False

    sample_code = 'API_KEY = "sk-live-secret-token-1234567890"\nresult = eval(user_input)\n'
    findings = scan_code_for_static_findings("app.py", sample_code)
    rule_ids = {f["rule_id"] for f in findings}
    assert "HARDCODED_SECRET" in rule_ids
    assert "DYNAMIC_CODE_EXEC" in rule_ids
