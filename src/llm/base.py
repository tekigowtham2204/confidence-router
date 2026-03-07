"""LLM clients."""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

@dataclass
class LLMResponse:
    content: str
    model: str
    tokens_used: int = 0
    confidence: float = 1.0
    raw_response: Optional[dict] = None

class BaseLLMClient(ABC):
    @abstractmethod
    def generate(self, prompt: str, system_prompt: str = "", temperature: float = 0.3) -> LLMResponse:
        pass
    @abstractmethod
    def is_available(self) -> bool:
        pass
