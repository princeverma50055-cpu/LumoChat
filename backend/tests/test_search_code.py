import pytest

from app.code.sandbox import IsolatedCodeSandboxRunner, SecurityViolationError

def test_url_safety_validation():
    from app.search.engine import LumoSearchEngine
    engine = LumoSearchEngine()

    assert engine._is_safe_public_url("https://projectxhub.in/docs") is True
    assert engine._is_safe_public_url("http://localhost:8080/search") is False
    assert engine._is_safe_public_url("http://127.0.0.1:8000/admin") is False
    assert engine._is_safe_public_url("ftp://malicious.com/file") is False

def test_python_ast_security_blocking():
    runner = IsolatedCodeSandboxRunner()

    # Safe code passes inspection
    runner.validate_python_safety("print('Hello LUMO')")

    # Forbidden imports blocked
    with pytest.raises(SecurityViolationError, match="Import of restricted module"):
        runner.validate_python_safety("import subprocess\nsubprocess.run(['ls'])")

    with pytest.raises(SecurityViolationError, match="Call to restricted builtin"):
        runner.validate_python_safety("eval('__import__(\"os\").system(\"id\")')")

@pytest.mark.asyncio
async def test_sandbox_execution_python_success():
    runner = IsolatedCodeSandboxRunner()
    res = await runner.execute("python", "print(sum(range(5)))", timeout_seconds=3.0)
    assert res.exit_code == 0
    assert "10" in res.stdout
    assert res.timed_out is False
