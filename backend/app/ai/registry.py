from dataclasses import dataclass, field
from typing import Dict, List, Optional

@dataclass
class AIModelConfig:
    slug: str
    display_name: str
    provider_type: str  # "vllm" | "ollama" | "llamacpp"
    base_url: str
    context_window: int
    supports_vision: bool
    supports_tools: bool
    is_default: bool = False
    metadata: Dict = field(default_factory=dict)

class ModelRegistry:
    def __init__(self):
        self._models: Dict[str, AIModelConfig] = {
            "lumo-7b-instruct": AIModelConfig(
                slug="lumo-7b-instruct",
                display_name="LUMO 7B Instruct",
                provider_type="vllm",
                base_url="http://localhost:8001/v1",
                context_window=32768,
                supports_vision=False,
                supports_tools=True,
                is_default=True,
            ),
            "lumo-coder-14b": AIModelConfig(
                slug="lumo-coder-14b",
                display_name="LUMO Coder 14B",
                provider_type="vllm",
                base_url="http://localhost:8001/v1",
                context_window=65536,
                supports_vision=False,
                supports_tools=True,
            ),
            "lumo-vision-7b": AIModelConfig(
                slug="lumo-vision-7b",
                display_name="LUMO Vision 7B",
                provider_type="vllm",
                base_url="http://localhost:8002/v1",
                context_window=16384,
                supports_vision=True,
                supports_tools=False,
            ),
            "lumo-local-llama3": AIModelConfig(
                slug="lumo-local-llama3",
                display_name="LUMO Local Llama 3 8B",
                provider_type="ollama",
                base_url="http://localhost:11434",
                context_window=8192,
                supports_vision=False,
                supports_tools=True,
            ),
        }

    def get_model(self, slug: str) -> AIModelConfig:
        if slug not in self._models:
            raise ValueError(f"AI Model '{slug}' not found in registry.")
        return self._models[slug]

    def list_models(self) -> List[AIModelConfig]:
        return list(self._models.values())

    def get_default_model(self) -> AIModelConfig:
        for model in self._models.values():
            if model.is_default:
                return model
        return list(self._models.values())[0]

model_registry = ModelRegistry()
