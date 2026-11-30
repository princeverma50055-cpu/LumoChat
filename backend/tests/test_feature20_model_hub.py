from __future__ import annotations

import pytest

from backend.app.ai.model_hub import (
    SelfHostedModelHubEngine,
    calculate_vram_requirements,
    generate_deployment_bundle,
    validate_inference_node_url,
)


def test_vram_calculator_and_deploy_generator() -> None:
    calc = calculate_vram_requirements(
        model_id="qwen2.5-coder-32b",
        quantization="Q4_K_M",
        context_length=32768,
        concurrent_users=2,
    )
    assert calc["breakdown_gb"]["weights_gb"] > 15.0
    assert calc["breakdown_gb"]["total_vram_gb"] > calc["breakdown_gb"]["weights_gb"]
    assert calc["recommendation"]["gpu_vram_gb"] >= calc["breakdown_gb"]["total_vram_gb"]

    bundle = generate_deployment_bundle(
        model_id="qwen2.5-coder-32b",
        target="vllm_docker",
        quantization="AWQ_4BIT",
        context_length=32768,
    )
    assert "vllm/vllm-openai" in bundle["code"]
    assert "lumo-pro-ultra" in bundle["code"]


def test_node_url_validator_blocks_metadata_ip() -> None:
    assert validate_inference_node_url("http://localhost:8000/v1/") == "http://localhost:8000/v1"
    with pytest.raises(ValueError):
        validate_inference_node_url("http://169.254.169.254/latest/meta-data")


def test_model_hub_catalog_filter() -> None:
    hub = SelfHostedModelHubEngine()
    ultra_models = hub.list_catalog(profile_filter="lumo-pro-ultra")
    assert len(ultra_models) >= 2
    assert all(m["lumo_profile"] == "lumo-pro-ultra" for m in ultra_models)
