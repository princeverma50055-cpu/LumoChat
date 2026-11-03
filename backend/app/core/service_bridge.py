from __future__ import annotations

from typing import Any

from backend.app.core.service_loader import load_domain_module, service_registry


def get_brain_engine() -> Any:
    mod = load_domain_module("brain", "brain_engine")
    return getattr(mod, "lumo_brain_engine", None) or service_registry.get_instance("brain", "brain_engine")


def get_memory_brain() -> Any:
    mod = load_domain_module("memory", "memory_brain")
    return getattr(mod, "lumo_memory_brain", None) or service_registry.get_instance("memory", "memory_brain")


def get_knowledge_reasoner() -> Any:
    mod = load_domain_module("knowledge_engine", "knowledge_reasoning")
    return getattr(mod, "lumo_knowledge_reasoner", None) or service_registry.get_instance("knowledge_engine", "knowledge_reasoning")


def get_safety_evaluator() -> Any:
    mod = load_domain_module("ai_security", "safety_evaluator")
    return getattr(mod, "lumo_safety_evaluator", None) or service_registry.get_instance("ai_security", "safety_evaluator")


def get_agent_workflow_engine() -> Any:
    mod = load_domain_module("agent_intelligence", "workflow_engine")
    return getattr(mod, "lumo_workflow_engine", None) or service_registry.get_instance("agent_intelligence", "workflow_engine")


def get_multimodal_router() -> Any:
    mod = load_domain_module("multimodal", "multimodal_router")
    return getattr(mod, "lumo_multimodal_router", None) or service_registry.get_instance("multimodal", "multimodal_router")


def get_personalization_engine() -> Any:
    mod = load_domain_module("personalization", "personalization_engine")
    return getattr(mod, "lumo_personalization_engine", None) or service_registry.get_instance("personalization", "personalization_engine")


def get_incident_detector() -> Any:
    mod = load_domain_module("ai_observability", "incident_detector")
    return getattr(mod, "lumo_incident_detector", None) or service_registry.get_instance("ai_observability", "incident_detector")


def get_benchmark_runner() -> Any:
    mod = load_domain_module("ai_evaluation", "benchmark_runner")
    return getattr(mod, "lumo_benchmark_runner", None) or service_registry.get_instance("ai_evaluation", "benchmark_runner")


def get_model_optimizer() -> Any:
    mod = load_domain_module("optimization", "model_optimizer")
    return getattr(mod, "lumo_model_optimizer", None) or service_registry.get_instance("optimization", "model_optimizer")
