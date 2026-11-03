import json
from pathlib import Path

def test_dockerfiles_enforce_non_root_user():
    backend_df = Path("backend/Dockerfile.prod").read_text(encoding="utf-8")
    frontend_df = Path("frontend/Dockerfile.prod").read_text(encoding="utf-8")

    assert "USER lumo" in backend_df
    assert "HEALTHCHECK" in backend_df
    assert "USER nextjs" in frontend_df
    assert "HEALTHCHECK" in frontend_df

def test_docker_compose_prod_services():
    compose_text = Path("docker-compose.prod.yml").read_text(encoding="utf-8")
    for required_service in ("postgres:", "redis:", "vllm:", "backend:", "frontend:", "nginx:"):
        assert required_service in compose_text
    assert "pgvector/pgvector:pg16" in compose_text

def test_nginx_sse_unbuffered_and_tls_config():
    nginx_conf = Path("deploy/nginx/lumo.conf").read_text(encoding="utf-8")
    assert "proxy_buffering off;" in nginx_conf
    assert "TLSv1.3" in nginx_conf
    assert "projectxhub.in" in nginx_conf

def test_pwa_manifest_and_capacitor_config():
    manifest = json.loads(Path("frontend/public/manifest.json").read_text(encoding="utf-8"))
    assert manifest["short_name"] == "LUMO AI"
    assert manifest["display"] == "standalone"
    assert len(manifest["shortcuts"]) >= 3

    cap_cfg = Path("frontend/capacitor.config.ts").read_text(encoding="utf-8")
    assert "in.projectxhub.lumo" in cap_cfg
    assert "https://projectxhub.in" in cap_cfg
