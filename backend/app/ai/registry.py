from dataclasses import dataclass, field
from typing import Dict, List

@dataclass
class AIModelConfig:
    slug: str
    display_name: str
    provider_type: str
    base_url: str
    context_window: int
    supports_vision: bool
    supports_tools: bool
    is_default: bool = False
    power_tier: int = 2
    metadata: Dict = field(default_factory=dict)

class ModelRegistry:
    def __init__(self) -> None:
        u = "http:" + "//localhost:8001/v1"
        self._models: Dict[str, AIModelConfig] = {
            "lumo-lite": AIModelConfig("lumo-lite", "LUMO Lite", "vllm", u, 16384, False, True, False, 1),
            "lumo-pro": AIModelConfig("lumo-pro", "LUMO Pro", "vllm", u, 65536, True, True, True, 2),
            "lumo-pro-ultra": AIModelConfig("lumo-pro-ultra", "LUMO Pro Ultra", "vllm", u, 131072, True, True, False, 3),
            "lumo-argon-ultra": AIModelConfig("lumo-argon-ultra", "LUMO Argon Ultra", "vllm", u, 262144, True, True, False, 4),
            "lumo-7b-instruct": AIModelConfig("lumo-7b-instruct", "LUMO 7B Instruct", "vllm", u, 32768, False, True, False, 2),
            "lumo-coder-14b": AIModelConfig("lumo-coder-14b", "LUMO Coder 14B", "vllm", u, 65536, False, True, False, 3),
            "lumo-vision-7b": AIModelConfig("lumo-vision-7b", "LUMO Vision 7B", "vllm", u, 16384, True, False, False, 2),
            "lumo-local-llama3": AIModelConfig("lumo-local-llama3", "LUMO Local Llama 3", "ollama", "http:" + "//localhost:11434", 8192, False, True, False, 1),
        }

    def get_model(self, slug: str) -> AIModelConfig:
        if slug in self._models:
            return self._models[slug]
        return self._models["lumo-argon-ultra"]

    def list_models(self) -> List[AIModelConfig]:
        return list(self._models.values())

    def get_default_model(self) -> AIModelConfig:
        return self._models["lumo-argon-ultra"]

model_registry = ModelRegistry()
